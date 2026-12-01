"""Clean the built rows and write the three split files.

    python scripts/prepare_data.py --input ROWS.jsonl --output-dir FOLDER_OUTSIDE_THE_REPO

The output holds real data, so the script refuses to write inside the repo.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.config import SEED, SPLIT_ROWS  # noqa: E402
from shorts_ft.data.io import read_jsonl_with_rejects, sha256_file  # noqa: E402
from shorts_ft.data.prepare import clean_rows, make_splits, verify_splits, write_splits  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-rows", type=int, default=SPLIT_ROWS["validation"])
    parser.add_argument("--test-rows", type=int, default=SPLIT_ROWS["test"])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    if out.is_relative_to(ROOT):
        parser.error(f"{out} is inside the repo. Real data must stay outside it.")

    rows, bad_lines = read_jsonl_with_rejects(args.input)
    cleaned = clean_rows(rows)
    splits = make_splits(
        cleaned.kept, validation_rows=args.validation_rows, test_rows=args.test_rows, seed=args.seed
    )
    write_splits(splits, out)
    report = {
        "input_sha256": sha256_file(args.input),
        "lines_read": len(rows) + len(bad_lines),
        "rejected": dict(Counter(reason for _, reason in bad_lines) + cleaned.rejected),
        "rows": {name: len(part) for name, part in splits.items()},
        "overlaps": verify_splits(splits),
        "seed": args.seed,
        "sha256": {name: sha256_file(out / f"{name}.jsonl") for name in splits},
    }
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
