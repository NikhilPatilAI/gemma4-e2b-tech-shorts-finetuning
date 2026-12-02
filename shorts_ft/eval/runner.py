"""Write one JSONL file of outputs per arm. Finished items are skipped, so a run can resume."""

import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from shorts_ft.eval.arms import MODEL_ARMS, arm_messages, fixed_text
from shorts_ft.inference.decoding import EVAL_DECODING, DecodingConfig
from shorts_ft.inference.generate import generate_batch


def read_outputs(path: str | Path) -> dict[int, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["index"]: row for row in rows}


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row(item: Any, arm: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "arm": arm,
        "index": item.index,
        "cluster": getattr(item, "cluster", None),
        "style": getattr(item, "style", None),
        "topic_id": getattr(item, "topic_id", None),
        **result,
    }


def write_fixed_arm(items: list[Any], arm: str, out_path: str | Path) -> None:
    done = read_outputs(out_path)
    _append(
        Path(out_path), [_row(item, arm, fixed_text(item, arm)) for item in items if item.index not in done]
    )


def run_model_arm(
    items: list[Any],
    arm: str,
    out_path: str | Path,
    model: Any,
    processor: Any,
    decoding: DecodingConfig = EVAL_DECODING,
    batch_size: int = 8,
    messages: Callable[[Any, str], list[dict[str, str]]] = arm_messages,
    adapter_on: bool | None = None,
    generate: Callable[..., list[dict[str, Any]]] = generate_batch,
) -> None:
    """Generate for every unfinished item. Base arms run inside model.disable_adapter()."""
    adapter_on = MODEL_ARMS[arm] if adapter_on is None else adapter_on
    done = read_outputs(out_path)
    todo = [item for item in items if item.index not in done]
    with nullcontext() if adapter_on else model.disable_adapter():
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            results = generate(model, processor, [messages(item, arm) for item in batch], decoding)
            _append(
                Path(out_path), [_row(item, arm, result) for item, result in zip(batch, results, strict=True)]
            )
