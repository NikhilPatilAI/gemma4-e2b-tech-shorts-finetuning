"""Score a run folder and write results/eval_<split>_<run>_<date>.json and .md.

    python scripts/score_eval.py --run-dir RUN_FOLDER --split-dir SPLITS
    python scripts/score_eval.py --run-dir RUN_FOLDER --split-dir SPLITS --private   # smoke tests

The run folder comes from notebooks/Gemma4_E2B_Eval.ipynb. It holds real text and stays outside the
repo. The result files hold only numbers. The git tree must be clean, so the recorded scoring commit
is the code that ran. --private writes to results/private/, which git ignores.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.eval.pipeline import load_run, run_record  # noqa: E402
from shorts_ft.eval.report import to_markdown  # noqa: E402
from shorts_ft.gitinfo import clean_head_sha  # noqa: E402
from shorts_ft.results import write_record  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--private", action="store_true", help="write to results/private (not committed)")
    args = parser.parse_args()

    scoring_sha = clean_head_sha(ROOT)
    run = load_run(args.run_dir, args.split_dir)
    record = run_record(run, scoring_sha, n_boot=args.n_boot)
    folder = ROOT / "results" / ("private" if args.private else "")
    name = f"eval_{run.meta['split']}_{run.meta['run_name']}_{date.today().isoformat()}.json"
    path = write_record(folder / name, record)
    path.with_suffix(".md").write_text(to_markdown(record), encoding="utf-8", newline="\n")
    print(to_markdown(record))
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
