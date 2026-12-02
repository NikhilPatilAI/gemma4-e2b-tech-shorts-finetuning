import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import human_check  # noqa: E402


def test_scripts_show_help():
    for script in ("score_eval.py", "run_judge.py", "human_check.py"):
        done = subprocess.run(
            [sys.executable, f"scripts/{script}", "--help"], cwd=ROOT, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr


def test_run_judge_refuses_to_run_without_prices(tmp_path):
    done = subprocess.run(
        [
            sys.executable,
            "scripts/run_judge.py",
            "--run-dir",
            str(tmp_path),
            "--split-dir",
            str(tmp_path),
            "--cap",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0
    assert "--input-price" in done.stderr


def test_rating_saves_after_every_answer_and_can_stop(tmp_path):
    pairs = [{"pair": k, "prompt": f"p{k}", "A": "a", "B": "b"} for k in range(3)]
    (tmp_path / "human").mkdir()
    (tmp_path / "human" / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    answers = iter(["x", "a", "t", "q"])
    human_check.rate(Namespace(run_dir=tmp_path), ask=lambda prompt: next(answers))
    saved = json.loads((tmp_path / "human" / "ratings.json").read_text(encoding="utf-8"))
    assert saved == {"0": "A", "1": "tie"}
    more = iter(["b"])
    human_check.rate(Namespace(run_dir=tmp_path), ask=lambda prompt: next(more))
    saved = json.loads((tmp_path / "human" / "ratings.json").read_text(encoding="utf-8"))
    assert saved == {"0": "A", "1": "tie", "2": "B"}


@pytest.mark.parametrize("bad", ["adapter", ":base", "adapter:"])
def test_bad_pair_flag_is_rejected(bad):
    from argparse import ArgumentTypeError

    import run_judge

    with pytest.raises(ArgumentTypeError):
        run_judge.pair(bad)
