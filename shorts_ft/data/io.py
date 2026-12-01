"""JSONL reading, writing, and file hashing."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def read_jsonl_with_rejects(path: str | Path) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Return the good rows and, for each bad line, its number and the reason."""
    rows: list[dict[str, Any]] = []
    rejects: list[tuple[int, str]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                rejects.append((number, "not valid JSON"))
                continue
            if isinstance(value, dict):
                rows.append(value)
            else:
                rejects.append((number, "not a JSON object"))
    return rows, rejects


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows, rejects = read_jsonl_with_rejects(path)
    if rejects:
        number, reason = rejects[0]
        raise ValueError(f"{Path(path).name}:{number} is {reason}")
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
