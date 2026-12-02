"""Blind human check of 30 random pairs.

    python scripts/human_check.py sample --run-dir RUN --split-dir SPLITS --first adapter --second base
    python scripts/human_check.py rate --run-dir RUN
    python scripts/human_check.py score --run-dir RUN --judge-file RUN/judge/adapter_vs_base.jsonl

sample writes human/pairs.json (what you see) and human/key.json (which system is A). Do not open the
key until you finish rating. rate shows one pair at a time and saves after every answer. score writes
human/score.json, which holds only counts.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.eval.human import make_blind_pairs, score_human  # noqa: E402
from shorts_ft.eval.pipeline import load_run  # noqa: E402
from shorts_ft.eval.runner import read_outputs  # noqa: E402

ANSWERS = {"a": "A", "b": "B", "t": "tie"}


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sample(args: argparse.Namespace) -> None:
    run = load_run(args.run_dir, args.split_dir)
    texts = [
        {i: row["text"] for i, row in read_outputs(args.run_dir / "outputs" / f"{arm}.jsonl").items()}
        for arm in (args.first, args.second)
    ]
    pairs, key = make_blind_pairs(run.items, texts[0], texts[1], args.first, args.second, args.n, args.seed)
    _write(args.run_dir / "human" / "pairs.json", pairs)
    _write(args.run_dir / "human" / "key.json", key)
    print(f"wrote {len(pairs)} pairs. Rate them before you look at key.json.")


def rate(args: argparse.Namespace, ask=input) -> None:
    pairs = _read(args.run_dir / "human" / "pairs.json")
    path = args.run_dir / "human" / "ratings.json"
    ratings = {int(k): v for k, v in _read(path).items()} if path.exists() else {}
    for pair in pairs:
        if pair["pair"] in ratings:
            continue
        print("=" * 80, f"\nPair {pair['pair'] + 1} of {len(pairs)}\n\n{pair['prompt']}\n")
        print(f"--- Script A ---\n{pair['A']}\n\n--- Script B ---\n{pair['B']}\n")
        answer = ""
        while answer not in (*ANSWERS, "q"):
            answer = ask("Better script? [a]  [b]  [t]ie  [q]uit: ").strip().lower()
        if answer == "q":
            break
        ratings[pair["pair"]] = ANSWERS[answer]
        _write(path, ratings)
    print(f"{len(ratings)} of {len(pairs)} pairs rated.")


def score(args: argparse.Namespace) -> None:
    key = _read(args.run_dir / "human" / "key.json")
    ratings = {int(k): v for k, v in _read(args.run_dir / "human" / "ratings.json").items()}
    judge = {}
    if args.judge_file:
        judge = {row["index"]: row["outcome"] for row in read_outputs(args.judge_file).values()}
    result = score_human(ratings, key, args.focus, judge)
    result |= {"focus": args.focus, "judge_file": args.judge_file.name if args.judge_file else None}
    _write(args.run_dir / "human" / "score.json", result)
    print(json.dumps(result, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("sample")
    one.add_argument("--run-dir", type=Path, required=True)
    one.add_argument("--split-dir", type=Path, required=True)
    one.add_argument("--first", default="adapter")
    one.add_argument("--second", default="base")
    one.add_argument("--n", type=int, default=30)
    one.add_argument("--seed", type=int, default=7)
    two = commands.add_parser("rate")
    two.add_argument("--run-dir", type=Path, required=True)
    three = commands.add_parser("score")
    three.add_argument("--run-dir", type=Path, required=True)
    three.add_argument("--judge-file", type=Path)
    three.add_argument("--focus", default="adapter")
    args = parser.parse_args()
    {"sample": sample, "rate": rate, "score": score}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
