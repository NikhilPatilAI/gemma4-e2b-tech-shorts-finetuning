"""End to end on a synthetic run folder: score it, judge it with a fake judge, and write the report."""

import json
from pathlib import Path

import pytest

from shorts_ft.data.build import build_corpus
from shorts_ft.data.io import read_jsonl, sha256_file
from shorts_ft.data.prepare import make_splits, write_splits
from shorts_ft.eval.grounding import load_topics
from shorts_ft.eval.items import eval_items
from shorts_ft.eval.judge import BudgetExceeded, JudgeReply, Pricing
from shorts_ft.eval.pipeline import judge_run, load_run, run_record, spent_so_far
from shorts_ft.eval.report import to_markdown
from shorts_ft.eval.runner import write_fixed_arm

SOURCES = Path(__file__).parent / "fixtures" / "synthetic_sources.jsonl"


@pytest.fixture
def run(tmp_path):
    split_dir = tmp_path / "splits"
    splits = make_splits(
        build_corpus(read_jsonl(SOURCES), target=120).rows, validation_rows=20, test_rows=20, seed=42
    )
    write_splits(splits, split_dir)
    run_dir = tmp_path / "eval" / "validation_smoke"
    items = eval_items(read_jsonl(split_dir / "validation.jsonl"))[:6]
    for arm in ("template", "reference"):
        write_fixed_arm(items, arm, run_dir / "outputs" / f"{arm}.jsonl")
    # The "adapter" here is the reference text, and the "base" is the template, so results are known.
    write_fixed_arm(items, "reference", run_dir / "outputs" / "adapter.jsonl")
    write_fixed_arm(items, "template", run_dir / "outputs" / "base.jsonl")
    counts = {"tokens": 10, "nll": 12.0, "correct": 7, "template_tokens": 6, "template_nll": 1.0}
    counts |= {"template_correct": 6, "content_tokens": 4, "content_nll": 11.0, "content_correct": 1}
    loss = [{"index": item.index, **counts} for item in items]
    (run_dir / "loss").mkdir(parents=True)
    (run_dir / "loss" / "adapter.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in loss), encoding="utf-8"
    )
    meta = {
        "run_name": "validation_smoke",
        "split": "validation",
        "item_indices": [item.index for item in items],
        "created": "2026-12-02",
        "git_sha": "a" * 40,
        "model_id": "google/gemma-4-E2B-it",
        "model_revision": "r" * 40,
        "adapter_id": "drive:full_final_adapter",
        "adapter_sha256": "b" * 64,
        "decoding": {"do_sample": False, "max_new_tokens": 640},
        "seed": 42,
        "dataset_sha256": {
            name: sha256_file(split_dir / f"{name}.jsonl") for name in ("train", "validation", "test")
        },
        "timings_seconds": {"adapter": 1.0},
        "versions": {"torch": "x"},
        "gpu": "fake",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir, split_dir, items


class FakeJudge:
    model = "gpt-6-sol"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user, schema, name="verdict"):
        self.calls += 1
        if name == "claims":
            text = json.dumps({"claims": [{"text": "x", "label": "unsupported"}]})
        else:
            # Prefer the script that is not the generic template, wherever it is shown.
            script_a = user.split("<script_a>")[1].split("</script_a>")[0]
            choice = "B" if "Here is what changed and why it matters." in script_a else "A"
            names = ("hook", "structure_timing", "style", "clarity", "factual_caution", "overall")
            text = json.dumps({name: choice for name in names} | {"reason": "r"})
        return JudgeReply(text=text, input_tokens=1000, output_tokens=100, model=self.model)


def test_load_run_checks_the_split_hashes(run):
    run_dir, split_dir, items = run
    loaded = load_run(run_dir, split_dir)
    assert [item.index for item in loaded.items] == [item.index for item in items]
    (split_dir / "train.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_run(run_dir, split_dir)


def test_record_holds_every_required_field_and_no_text(run):
    run_dir, split_dir, items = run
    judge_run(run_dir, split_dir, FakeJudge(), Pricing(1, 1), cap_usd=5, pairs=[("adapter", "base")])
    record = run_record(load_run(run_dir, split_dir), scoring_git_sha="c" * 40, n_boot=200)
    metrics = record["metrics"]
    assert set(metrics["arms"]) == {"adapter", "base", "template", "reference"}
    # Both arms here follow the trained layout, so the paired difference is exactly zero.
    assert metrics["comparisons"]["adapter_vs_base"]["strict_pass"]["point"] == 0.0
    assert metrics["judge"]["adapter_vs_base"]["overall"]["win"]["point"] == 1.0
    assert metrics["loss"]["adapter"]["template"]["accuracy"] == 1.0
    assert record["details"]["scoring_git_sha"] == "c" * 40
    dumped = json.dumps(record)
    for item in items:
        assert item.topic not in dumped and item.reference not in dumped
    markdown = to_markdown(record)
    assert "adapter" in markdown and "Judge" in markdown
    for item in items:
        assert item.topic not in markdown


def test_judge_run_resumes_and_respects_the_global_cap(run):
    run_dir, split_dir, _ = run
    judge = FakeJudge()
    with pytest.raises(BudgetExceeded):
        judge_run(run_dir, split_dir, judge, Pricing(1, 1), cap_usd=0.005, pairs=[("adapter", "base")])
    spent = spent_so_far(run_dir.parent)
    assert 0 < spent <= 0.005
    calls = judge.calls
    with pytest.raises(BudgetExceeded):
        judge_run(run_dir, split_dir, judge, Pricing(1, 1), cap_usd=0.005, pairs=[("adapter", "base")])
    assert judge.calls == calls  # nothing paid twice, and the cap counts earlier spending


def test_grounding_claims_are_judged_once_per_output(run):
    run_dir, split_dir, _ = run
    topics = load_topics()[:2]
    rows = [
        {"arm": "adapter", "index": i, "topic_id": t["id"], "text": "a script"} for i, t in enumerate(topics)
    ]
    for condition in ("with", "without"):
        path = run_dir / "grounding" / f"adapter_{condition}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    judge = FakeJudge()
    judge_run(run_dir, split_dir, judge, Pricing(1, 1), cap_usd=5, pairs=[], grounding=True)
    assert judge.calls == 4
    judge_run(run_dir, split_dir, judge, Pricing(1, 1), cap_usd=5, pairs=[], grounding=True)
    assert judge.calls == 4
    record = run_record(load_run(run_dir, split_dir), scoring_git_sha="c" * 40, n_boot=200)
    grounding = record["metrics"]["grounding"]["adapter"]
    assert grounding["with"]["has_flagged"]["point"] == 1.0
    assert grounding["with_minus_without"]["flagged"]["point"] == 0.0
