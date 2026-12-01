"""Copy the 2026-07-13 training metrics out of the original notebook's saved output.

The numbers are read from the notebook as committed in e3ad584. Nothing is typed in by hand.

    python scripts/extract_training_run.py            # write the results file
    python scripts/extract_training_run.py --print    # print it instead
"""

import argparse
import ast
import html
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shorts_ft.config import MODEL_ID, SEED, SPLIT_SHA256  # noqa: E402
from shorts_ft.results import make_record, to_json, write_record  # noqa: E402

COMMIT = "e3ad584"
NOTEBOOK = "Gemma4_E2B_Colab_Training.ipynb"
OUTPUT = ROOT / "results" / "training_run_2026-07-13.json"


def load_notebook() -> dict:
    done = subprocess.run(
        ["git", "show", f"{COMMIT}:{NOTEBOOK}"], cwd=ROOT, capture_output=True, check=True
    )
    return json.loads(done.stdout.decode("utf-8"))


def stream_text(cell: dict) -> str:
    return "".join("".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream")


def html_rows(cell: dict) -> list[list[str]]:
    rows = []
    for output in cell["outputs"]:
        markup = "".join(output.get("data", {}).get("text/html", []))
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", markup, re.S):
            rows.append([html.unescape(c).strip() for c in re.findall(r"<td>(.*?)</td>", row, re.S)])
    return rows


def dict_after(text: str, marker: str) -> dict:
    match = re.search(re.escape(marker) + r"(\{.*?\})", text, re.S)
    if match is None:
        raise ValueError(f"no metrics found after {marker!r}")
    return ast.literal_eval(match.group(1))


def extract() -> dict:
    cells = load_notebook()["cells"]
    training = cells[24]
    text = stream_text(training)

    evaluations = []
    for row in html_rows(training):
        if len(row) == 6 and row[0] in {"100", "200", "282"}:
            evaluations.append(
                {
                    "step": int(row[0]),
                    "training_loss": float(row[1]),
                    "validation_loss": float(row[2]),
                    "entropy": float(row[3]),
                    "num_tokens": float(row[4]),
                    "mean_token_accuracy": float(row[5]),
                }
            )
    if [e["step"] for e in evaluations] != [100, 200, 282]:
        raise ValueError(f"unexpected evaluation steps: {[e['step'] for e in evaluations]}")

    final = dict_after(text, "Final validation: ")
    train = dict_after(text, "new run\n")
    versions = dict(re.findall(r"^(\w+): (\d\S*)$", stream_text(cells[8]), re.M))
    bnb = re.search(r"BitsAndBytes: (\S+)", stream_text(cells[5]))
    params = re.search(r"trainable params: ([\d,]+) \|\| all params: ([\d,]+)", stream_text(cells[20]))
    targets = re.search(r"Verified (\d+) text-only Linear4bit targets", stream_text(cells[20]))
    gpu = re.search(r"GPU: (.+?) \| VRAM: ([\d.]+) GB", stream_text(cells[2]))
    dtype = re.search(r"Training dtype: (\S+)", stream_text(cells[18]))
    versions["bitsandbytes"] = bnb.group(1)

    return make_record(
        "training_run",
        run_date="2026-07-13",
        git_sha=None,
        model_id=MODEL_ID,
        model_revision=None,
        adapter_id="Google Drive: gemma4_viral_tech/full_final_adapter",
        adapter_sha256=None,
        decoding=None,
        seed=SEED,
        dataset_sha256=dict(SPLIT_SHA256),
        unknown={
            "git_sha": "The repo did not exist at training time. The notebook was committed on 2026-07-16.",
            "model_revision": "The notebook did not pin or print a revision. Commit dates on the model repo "
            "point to 9dbdf8a839e4, the last commit before 2026-07-13.",
            "adapter_sha256": "The adapter file has not been hashed yet.",
            "decoding": "No text was generated for these metrics.",
        },
        metrics={
            "evaluations_on_validation": evaluations,
            "final_validation": final,
            "train": train,
            "validation_rows": 250,
            "train_rows": 4500,
        },
        details={
            "source": f"saved output of {NOTEBOOK} at commit {COMMIT}, cells 2, 5, 8, 18, 20, 24",
            "dataset_sha256_basis": "Hashes of the local split files. The notebook did not print hashes.",
            "gpu": gpu.group(1),
            "gpu_vram_gb_printed": float(gpu.group(2)),
            "dtype_printed": dtype.group(1),
            "versions_printed": versions,
            "trainable_params": int(params.group(1).replace(",", "")),
            "all_params": int(params.group(2).replace(",", "")),
            "lora_target_modules": int(targets.group(1)),
            "test_split_evaluated": False,
            "base_model_evaluated": False,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="to_stdout")
    args = parser.parse_args()
    record = extract()
    if args.to_stdout:
        sys.stdout.reconfigure(encoding="utf-8")
        print(to_json(record), end="")
    else:
        print(f"wrote {write_record(OUTPUT, record).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
