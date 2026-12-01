import json
import subprocess
import sys
from pathlib import Path

import pytest

from shorts_ft.results import REQUIRED_FIELDS, make_record, write_record

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "e3ad584"
TRAINING_RESULT = ROOT / "results" / "training_run_2026-07-13.json"


def full_fields():
    return {
        "run_date": "2026-12-01",
        "git_sha": "a" * 40,
        "model_id": "m",
        "model_revision": "r",
        "adapter_id": "a",
        "adapter_sha256": "b" * 64,
        "decoding": {"do_sample": False},
        "seed": 42,
        "dataset_sha256": {"test": "c" * 64},
    }


def test_complete_record_is_accepted(tmp_path):
    record = make_record("demo", metrics={"x": 1}, **full_fields())
    path = write_record(tmp_path / "r.json", record)
    assert json.loads(path.read_text(encoding="utf-8"))["metrics"] == {"x": 1}


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_field_needs_a_reason(field):
    fields = full_fields()
    fields[field] = None
    with pytest.raises(ValueError, match=field):
        make_record("demo", metrics={"x": 1}, **fields)
    record = make_record("demo", metrics={"x": 1}, unknown={field: "why"}, **fields)
    assert record["unknown"] == {field: "why"}


def test_reason_for_a_known_field_is_rejected():
    with pytest.raises(ValueError, match="seed"):
        make_record("demo", metrics={"x": 1}, unknown={"seed": "why"}, **full_fields())


def test_unexpected_field_is_rejected():
    with pytest.raises(ValueError, match="extra"):
        make_record("demo", metrics={"x": 1}, extra=1, **full_fields())


def test_empty_metrics_are_rejected():
    with pytest.raises(ValueError, match="metrics"):
        make_record("demo", metrics={}, **full_fields())


def test_results_are_never_overwritten(tmp_path):
    record = make_record("demo", metrics={"x": 1}, **full_fields())
    write_record(tmp_path / "r.json", record)
    with pytest.raises(FileExistsError):
        write_record(tmp_path / "r.json", record)


def test_committed_training_result_matches_the_original_notebook():
    check = subprocess.run(
        ["git", "cat-file", "-e", f"{SOURCE_COMMIT}^{{commit}}"], cwd=ROOT, capture_output=True
    )
    if check.returncode != 0:
        pytest.skip("original notebook commit is not in this checkout")
    done = subprocess.run(
        [sys.executable, "scripts/extract_training_run.py", "--print"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert json.loads(done.stdout) == json.loads(TRAINING_RESULT.read_text(encoding="utf-8"))


def test_every_committed_result_is_complete():
    for path in (ROOT / "results").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        for field in REQUIRED_FIELDS:
            assert record[field] is not None or record["unknown"].get(field), f"{path.name}: {field}"


def test_data_report_markdown_is_generated_from_the_json():
    sys.path.insert(0, str(ROOT / "scripts"))
    from data_report import to_markdown

    for path in (ROOT / "results").glob("data_report_*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        assert path.with_suffix(".md").read_text(encoding="utf-8") == to_markdown(record)
