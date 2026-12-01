"""Local check on the real data. Skipped in CI, because the real data is never committed.

Set SHORTS_FT_ROWS to the frozen rows file to run it.
"""

import os
from pathlib import Path

import pytest

from shorts_ft.config import SEED, SPLIT_ROWS, SPLIT_SHA256
from shorts_ft.data.io import read_jsonl, sha256_file
from shorts_ft.data.prepare import clean_rows, make_splits, write_splits

ROWS = os.environ.get("SHORTS_FT_ROWS")


@pytest.mark.skipif(not ROWS, reason="SHORTS_FT_ROWS is not set")
def test_pipeline_reproduces_the_exact_training_files(tmp_path):
    cleaned = clean_rows(read_jsonl(Path(ROWS)))
    assert not cleaned.rejected
    splits = make_splits(
        cleaned.kept, validation_rows=SPLIT_ROWS["validation"], test_rows=SPLIT_ROWS["test"], seed=SEED
    )
    write_splits(splits, tmp_path)
    assert {name: sha256_file(tmp_path / f"{name}.jsonl") for name in splits} == SPLIT_SHA256
