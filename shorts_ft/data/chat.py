"""Checks for the system / user / assistant rows used in training."""

from pathlib import Path
from typing import Any

from shorts_ft.data.io import read_jsonl, sha256_file

ROLES = ["system", "user", "assistant"]
SPLITS = ("train", "validation", "test")


class ChatRowError(ValueError):
    """A row does not have the expected conversation shape."""


def validate_chat_row(row: dict[str, Any]) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ChatRowError("messages must be a list of objects")
    roles = [message.get("role") for message in messages]
    if roles != ROLES:
        raise ChatRowError(f"roles are {roles}, expected {ROLES}")
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ChatRowError(f"{message['role']} content is empty or not text")


def load_splits(
    folder: str | Path,
    *,
    expected_rows: dict[str, int] | None = None,
    expected_sha256: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load the three split files and stop on any wrong hash, count, or row."""
    folder = Path(folder)
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in SPLITS:
        path = folder / f"{name}.jsonl"
        wanted_hash = (expected_sha256 or {}).get(name)
        if wanted_hash is not None and sha256_file(path) != wanted_hash:
            raise ValueError(f"{path.name} hash does not match the expected dataset")
        rows = read_jsonl(path)
        wanted_rows = (expected_rows or {}).get(name)
        if wanted_rows is not None and len(rows) != wanted_rows:
            raise ValueError(f"{name} has {len(rows)} rows, expected {wanted_rows}")
        for index, row in enumerate(rows):
            try:
                validate_chat_row(row)
            except ChatRowError as error:
                raise ChatRowError(f"{path.name} row {index}: {error}") from error
        splits[name] = rows
    return splits
