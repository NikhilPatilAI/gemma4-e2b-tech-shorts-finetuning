"""Guards for the public repo: no real rows, no saved notebook output, no secrets."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,}|AIza[0-9A-Za-z_-]{30,}"
    r"|ghp_[A-Za-z0-9]{30,}|gsk_[A-Za-z0-9]{30,}"
)


def tracked_files():
    done = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [name for name in done.stdout.decode("utf-8").split("\0") if name and (ROOT / name).exists()]


def test_only_the_synthetic_fixture_is_committed_as_jsonl():
    found = [name for name in tracked_files() if name.endswith(".jsonl")]
    assert all(name.startswith("tests/fixtures/synthetic_") for name in found), found


def test_no_weights_or_archives_are_committed():
    bad = (".safetensors", ".bin", ".gguf", ".zip", ".pt")
    assert [name for name in tracked_files() if name.endswith(bad)] == []


def test_notebooks_have_no_saved_output():
    for name in tracked_files():
        if name.endswith(".ipynb"):
            notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                assert not cell.get("outputs"), f"{name} cell {index} has saved output"


def test_progress_log_is_not_committed():
    assert "PROGRESS.md" not in tracked_files()


def test_no_secret_shaped_strings():
    for name in tracked_files():
        text = (ROOT / name).read_text(encoding="utf-8", errors="ignore")
        assert not SECRET.search(text), f"secret-shaped string in {name}"
