"""Build templated rows from collected source records.

    python scripts/build_corpus.py --raw UNIFIED.jsonl --output ROWS_OUTSIDE_THE_REPO.jsonl

The trained rows were built on 2026-06-21 from 1,409 records. The raw file has grown since then, so a
rerun selects different sources. Training and evaluation use the frozen rows file, checked by hash.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.data.build import build_corpus  # noqa: E402
from shorts_ft.data.io import read_jsonl, sha256_file, write_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=5000)
    args = parser.parse_args()

    out = args.output.resolve()
    if out.is_relative_to(ROOT):
        parser.error(f"{out} is inside the repo. Real data must stay outside it.")
    corpus = build_corpus(read_jsonl(args.raw), args.target)
    write_jsonl(out, corpus.rows)
    print(json.dumps({**corpus.counts, "sha256": sha256_file(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
