"""One format for every number this project reports.

A result must say when it ran, on which code, model, adapter, data, and settings. A field can be
empty only when the record also says why it is unknown.
"""

import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "run_date",
    "git_sha",
    "model_id",
    "model_revision",
    "adapter_id",
    "adapter_sha256",
    "decoding",
    "seed",
    "dataset_sha256",
)


def make_record(
    kind: str,
    *,
    metrics: dict[str, Any],
    unknown: dict[str, str] | None = None,
    details: dict[str, Any] | None = None,
    **fields: Any,
) -> dict[str, Any]:
    unknown = dict(unknown or {})
    extra = set(fields) - set(REQUIRED_FIELDS)
    if extra:
        raise ValueError(f"unexpected fields: {sorted(extra)}")
    if not metrics:
        raise ValueError("metrics is empty")
    for name in REQUIRED_FIELDS:
        missing = fields.get(name) is None
        if missing and not unknown.get(name):
            raise ValueError(f"{name} is missing and no reason is given")
        if not missing and name in unknown:
            raise ValueError(f"{name} has a value, so it cannot also be unknown")
    record: dict[str, Any] = {"kind": kind}
    record.update({name: fields.get(name) for name in REQUIRED_FIELDS})
    record["unknown"] = unknown
    record["metrics"] = metrics
    record["details"] = dict(details or {})
    return record


def to_json(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def write_record(path: str | Path, record: dict[str, Any]) -> Path:
    """Write a result once. An existing result is never replaced silently."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(to_json(record))
    return path
