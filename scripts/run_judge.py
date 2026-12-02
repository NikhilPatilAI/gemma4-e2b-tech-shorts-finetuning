"""Judge a run folder with a model on Microsoft Foundry. Paid: it stops at the spending cap.

    python scripts/run_judge.py --run-dir RUN_FOLDER --split-dir SPLITS \
        --input-price 1.25 --output-price 10 --cap 20 --pair adapter:base [--pair adapter:base_prompted] \
        [--grounding] [--limit 2]

Prices are US dollars per million tokens for the judge deployment. They are required, because the cap
can only be enforced with them. The endpoint, deployment, and the name of the environment variable
that holds the key come from flags or from JUDGE_BASE_URL, JUDGE_DEPLOYMENT, and JUDGE_KEY_ENV. The
key itself is never printed. Every paid call is saved, so a stopped run resumes without paying twice,
and the cap counts every run under the same evaluation folder.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.eval.judge import BudgetExceeded, FoundryJudge, Pricing  # noqa: E402
from shorts_ft.eval.pipeline import judge_run, spent_so_far  # noqa: E402


def pair(value: str) -> tuple[str, str]:
    focus, _, other = value.partition(":")
    if not focus or not other:
        raise argparse.ArgumentTypeError("use FOCUS:OTHER, for example adapter:base")
    return focus, other


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--pair", type=pair, action="append", default=[])
    parser.add_argument("--grounding", action="store_true")
    parser.add_argument("--limit", type=int, help="judge only the first N items (smoke test)")
    parser.add_argument("--cap", type=float, required=True, help="total USD for every run under this root")
    parser.add_argument("--input-price", type=float, required=True, help="USD per million input tokens")
    parser.add_argument("--output-price", type=float, required=True, help="USD per million output tokens")
    parser.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL"))
    parser.add_argument("--deployment", default=os.environ.get("JUDGE_DEPLOYMENT"))
    parser.add_argument("--key-env", default=os.environ.get("JUDGE_KEY_ENV"))
    parser.add_argument("--reasoning-effort", default="low")
    args = parser.parse_args()
    if not (args.base_url and args.deployment and args.key_env):
        parser.error("set --base-url, --deployment, and --key-env, or the JUDGE_* variables")
    if not args.pair and not args.grounding:
        parser.error("nothing to judge: add --pair or --grounding")

    judge = FoundryJudge(args.base_url, args.deployment, args.key_env, reasoning_effort=args.reasoning_effort)
    pricing = Pricing(args.input_price, args.output_price)
    before = spent_so_far(args.run_dir.parent)
    try:
        guard = judge_run(
            args.run_dir, args.split_dir, judge, pricing, args.cap, args.pair, args.grounding, args.limit
        )
    except BudgetExceeded as stop:
        print(f"Stopped at the cap: {stop}. Finished items are saved. Raise --cap to continue.")
        return 2
    print(f"{guard.calls} paid calls this time, ${guard.spent_usd - before:.4f}.")
    print(
        f"Total judge spending under {args.run_dir.parent.name}: ${guard.spent_usd:.4f} of ${args.cap:.2f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
