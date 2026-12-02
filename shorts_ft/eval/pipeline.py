"""Score and judge one run folder.

A run folder is written by notebooks/Gemma4_E2B_Eval.ipynb:

    meta.json                    what ran: code, model, adapter, data hashes, decoding, items
    outputs/<arm>.jsonl          one generated script per item
    loss/<arm>.jsonl             per-row loss aggregates on the reference answers
    grounding/<arm>_<with|without>.jsonl
The judge adds judge/*.jsonl and the human check adds human/*.json. Output files hold real topics, so
the folder stays outside the repo. Only aggregate numbers go into results/.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shorts_ft.data.io import read_jsonl, sha256_file
from shorts_ft.eval.grounding import (
    CLAIMS_SCHEMA,
    build_claims_prompt,
    load_topics,
    parse_claims,
    summarize_claims,
)
from shorts_ft.eval.items import EvalItem, eval_items
from shorts_ft.eval.judge import (
    BudgetGuard,
    CallLedger,
    JudgeClient,
    Pricing,
    ask,
    check_judge_family,
    run_pairwise,
)
from shorts_ft.eval.loss import summarize_losses
from shorts_ft.eval.runner import read_outputs
from shorts_ft.eval.scoring import compare_arms, score_arm, score_judge, train_index_and_classifiers
from shorts_ft.eval.stats import cluster_bootstrap, paired_difference
from shorts_ft.results import make_record

SPLITS = ("train", "validation", "test")
COMPARISONS = (("adapter", "base"), ("adapter", "base_prompted"), ("adapter", "template"))


@dataclass
class Run:
    folder: Path
    meta: dict[str, Any]
    items: list[EvalItem]
    train: list[dict[str, Any]]


def load_run(run_dir: str | Path, split_dir: str | Path) -> Run:
    run_dir, split_dir = Path(run_dir), Path(split_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    for name in SPLITS:
        if sha256_file(split_dir / f"{name}.jsonl") != meta["dataset_sha256"][name]:
            raise ValueError(f"{name}.jsonl hash does not match the run's meta.json")
    wanted = set(meta["item_indices"])
    items = [
        item for item in eval_items(read_jsonl(split_dir / f"{meta['split']}.jsonl")) if item.index in wanted
    ]
    return Run(run_dir, meta, items, read_jsonl(split_dir / "train.jsonl"))


def _ledger_rows(eval_root: str | Path) -> list[dict[str, Any]]:
    rows = []
    for path in Path(eval_root).glob("*/judge/calls.jsonl"):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def spent_so_far(eval_root: str | Path) -> float:
    """All judge spending recorded under the evaluation root, across every run, call by call."""
    return sum(row["cost_usd"] for row in _ledger_rows(eval_root))


def _judge_grounding(run: Run, judge: JudgeClient, guard: BudgetGuard, ledger: CallLedger) -> None:
    topics = {topic["id"]: topic for topic in load_topics()}
    for path in sorted((run.folder / "grounding").glob("*.jsonl")):
        cache = run.folder / "judge" / f"grounding_{path.stem}.jsonl"
        done = read_outputs(cache)
        for index, row in sorted(read_outputs(path).items()):
            if index in done:
                continue
            system, user = build_claims_prompt(topics[row["topic_id"]], row["text"])
            reply, cost = ask(
                judge, guard, ledger, f"{cache.stem}:{index}", system, user, CLAIMS_SCHEMA, "claims"
            )
            claims = parse_claims(reply.text)
            result = {
                "index": index,
                "topic_id": row["topic_id"],
                "summary": summarize_claims(claims),
                "claims": claims,
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "cost_usd": cost,
                "judge_model": reply.model,
            }
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(result) + "\n")


def judge_run(
    run_dir: str | Path,
    split_dir: str | Path,
    judge: JudgeClient,
    pricing: Pricing,
    cap_usd: float,
    pairs: list[tuple[str, str]],
    grounding: bool = False,
    limit: int | None = None,
) -> BudgetGuard:
    """Judge the listed pairs and, if asked, the grounding outputs. Stops at the cap for the whole root."""
    check_judge_family(judge.model)
    run = load_run(run_dir, split_dir)
    history = _ledger_rows(run.folder.parent)
    guard = BudgetGuard(
        cap_usd=cap_usd,
        pricing=pricing,
        spent_usd=sum(row["cost_usd"] for row in history),
        largest_call_usd=max((row["cost_usd"] for row in history), default=0.0),
    )
    ledger = CallLedger(run.folder / "judge" / "calls.jsonl")
    items = run.items[:limit] if limit else run.items
    for focus, other in pairs:
        run_pairwise(
            items,
            {i: row["text"] for i, row in read_outputs(run.folder / "outputs" / f"{focus}.jsonl").items()},
            {i: row["text"] for i, row in read_outputs(run.folder / "outputs" / f"{other}.jsonl").items()},
            judge,
            guard,
            run.folder / "judge" / f"{focus}_vs_{other}.jsonl",
            ledger,
        )
    if grounding:
        _judge_grounding(run, judge, guard, ledger)
    return guard


def _grounding_metrics(run: Run, n_boot: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in sorted((run.folder / "judge").glob("grounding_*_with.jsonl")):
        arm = path.stem.removeprefix("grounding_").removesuffix("_with")
        other = path.with_name(f"grounding_{arm}_without.jsonl")
        if not other.exists():
            continue
        both = [read_outputs(path), read_outputs(other)]
        shared = sorted(set(both[0]) & set(both[1]))
        topics = [both[0][i]["topic_id"] for i in shared]
        per_condition = {}
        for name, rows in zip(("with", "without"), both, strict=True):
            per_condition[name] = {
                "has_flagged": cluster_bootstrap(
                    [float(rows[i]["summary"]["has_flagged"]) for i in shared], topics, n_boot
                ),
                "mean_flagged": sum(rows[i]["summary"]["flagged"] for i in shared) / len(shared),
                "mean_claims": sum(rows[i]["summary"]["claims"] for i in shared) / len(shared),
            }
        per_condition["with_minus_without"] = {
            "flagged": paired_difference(
                [float(both[0][i]["summary"]["flagged"]) for i in shared],
                [float(both[1][i]["summary"]["flagged"]) for i in shared],
                topics,
                n_boot,
            )
        }
        per_condition["topics"] = len(shared)
        result[arm] = per_condition
    return result


def run_record(run: Run, scoring_git_sha: str, n_boot: int = 10000) -> dict[str, Any]:
    train_index, full, body = train_index_and_classifiers(run.train, seed=run.meta["seed"])
    outputs = {path.stem: read_outputs(path) for path in sorted((run.folder / "outputs").glob("*.jsonl"))}
    arms = {
        arm: score_arm(run.items, rows, train_index, full, body, n_boot=n_boot)
        for arm, rows in outputs.items()
    }
    comparisons = {
        f"{focus}_vs_{other}": compare_arms(
            run.items, outputs[focus], outputs[other], train_index, full, body, n_boot=n_boot
        )
        for focus, other in COMPARISONS
        if focus in outputs and other in outputs
    }
    wanted = {item.index for item in run.items}
    loss = {
        path.stem: summarize_losses([row for row in read_jsonl(path) if row["index"] in wanted])
        for path in sorted((run.folder / "loss").glob("*.jsonl"))
    }
    judge = {
        path.stem: score_judge(
            [row for row in read_outputs(path).values() if row["index"] in wanted], n_boot=n_boot
        )
        for path in sorted((run.folder / "judge").glob("*.jsonl"))
        if not path.stem.startswith("grounding_") and path.stem != "calls"
    }
    human_path = run.folder / "human" / "score.json"
    meta = run.meta
    return make_record(
        "evaluation",
        run_date=meta["created"],
        git_sha=meta["git_sha"],
        model_id=meta["model_id"],
        model_revision=meta["model_revision"],
        adapter_id=meta["adapter_id"],
        adapter_sha256=meta["adapter_sha256"],
        decoding=meta["decoding"],
        seed=meta["seed"],
        dataset_sha256=meta["dataset_sha256"],
        metrics={
            "split": meta["split"],
            "rows": len(run.items),
            "topics": len({item.cluster for item in run.items}),
            "arms": arms,
            "comparisons": comparisons,
            "loss": loss,
            "judge": judge,
            "grounding": _grounding_metrics(run, n_boot),
            "human": json.loads(human_path.read_text(encoding="utf-8")) if human_path.exists() else None,
        },
        details={
            "run_name": meta["run_name"],
            "scoring_git_sha": scoring_git_sha,
            "judge_spend_usd_in_run": sum(j["cost_usd"] for j in judge.values()),
            "timings_seconds": meta.get("timings_seconds"),
            "versions": meta.get("versions"),
            "gpu": meta.get("gpu"),
            "n_boot": n_boot,
            "interval": "95% percentile bootstrap over topics",
        },
    )
