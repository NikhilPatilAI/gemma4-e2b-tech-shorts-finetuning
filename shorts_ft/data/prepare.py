"""Clean rows, convert them to conversations, and split them by source.

Every style variant of a source has the same body. A random row split would put the same body in
train and test, so whole sources are assigned to one split.
"""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from shorts_ft.config import STYLES
from shorts_ft.data.io import write_jsonl
from shorts_ft.data.normalize import normalized_hash
from shorts_ft.prompts import SYSTEM_PROMPT, build_user_prompt

REQUIRED = ("id", "title", "script_type", "script", "source")

Row = dict[str, Any]
Splits = dict[str, list[Row]]


class LeakageError(ValueError):
    """Two splits share a source or a script."""


@dataclass(frozen=True)
class CleanResult:
    kept: list[Row]
    rejected: Counter[str]


def _problem(row: Row) -> str | None:
    for field in REQUIRED:
        if field not in row:
            return f"missing {field}"
        value = row[field]
        if not (value.strip() if isinstance(value, str) else value):
            return f"empty {field}"
    if row["script_type"] not in STYLES:
        return "unknown style"
    return None


def clean_rows(rows: list[Row]) -> CleanResult:
    """Drop malformed rows and duplicates. The reason for every dropped row is counted."""
    kept: list[Row] = []
    rejected: Counter[str] = Counter()
    ids: set[str] = set()
    scripts: set[str] = set()
    for row in rows:
        reason = _problem(row)
        if reason is None:
            script = normalized_hash(row["script"])
            if row["id"] in ids:
                reason = "duplicate id"
            elif script in scripts:
                reason = "duplicate script"
        if reason is not None:
            rejected[reason] += 1
            continue
        ids.add(row["id"])
        scripts.add(script)
        kept.append(row)
    return CleanResult(kept=kept, rejected=rejected)


def source_key(row: Row) -> str:
    source = row.get("source") or {}
    url = str(source.get("url") or "").strip()
    return url or f"{source.get('platform', 'unknown')}::{row.get('title', '')}"


def to_conversation(row: Row) -> dict[str, Any]:
    """Convert a row. visual_direction is left out because it has one value in every row."""
    answer = row["script"].strip()
    tags = " ".join(str(tag) for tag in row.get("hashtags", []) if str(tag).strip())
    if tags:
        answer += f"\n\nHASHTAGS: {tags}"
    prompt = build_user_prompt(
        row["title"],
        row["script_type"],
        platforms=", ".join(row.get("target_platforms") or ["youtube_shorts"]),
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def choose_groups(
    groups: list[tuple[str, list[Row]]], target: int, rng: random.Random
) -> tuple[list[tuple[str, list[Row]]], list[tuple[str, list[Row]]]]:
    """Pick whole groups whose sizes add up to exactly `target`. This is subset sum on shuffled groups."""
    shuffled = groups[:]
    rng.shuffle(shuffled)
    reachable: dict[int, list[int]] = {0: []}
    for index, (_, rows) in enumerate(shuffled):
        for total, picked in sorted(reachable.items(), reverse=True):
            new_total = total + len(rows)
            if new_total <= target and new_total not in reachable:
                reachable[new_total] = [*picked, index]
        if target in reachable:
            break
    if target not in reachable:
        raise ValueError(f"no set of whole groups has exactly {target} rows")
    picked_set = set(reachable[target])
    selected = [group for i, group in enumerate(shuffled) if i in picked_set]
    remaining = [group for i, group in enumerate(shuffled) if i not in picked_set]
    return selected, remaining


def make_splits(rows: list[Row], *, validation_rows: int, test_rows: int, seed: int) -> Splits:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[source_key(row)].append(row)
    rng = random.Random(seed)
    validation, remaining = choose_groups(sorted(grouped.items()), validation_rows, rng)
    test, train = choose_groups(remaining, test_rows, rng)
    splits: Splits = {}
    for name, groups in (("train", train), ("validation", validation), ("test", test)):
        part = [row for _, group in groups for row in group]
        rng.shuffle(part)
        splits[name] = part
    verify_splits(splits)
    return splits


def verify_splits(splits: Splits) -> dict[str, dict[str, int]]:
    sources = {name: {source_key(row) for row in rows} for name, rows in splits.items()}
    scripts = {name: {normalized_hash(row["script"]) for row in rows} for name, rows in splits.items()}
    overlaps: dict[str, dict[str, int]] = {}
    for left, right in combinations(splits, 2):
        counts = {
            "shared_sources": len(sources[left] & sources[right]),
            "shared_scripts": len(scripts[left] & scripts[right]),
        }
        bad = [name for name, value in counts.items() if value]
        if bad:
            raise LeakageError(f"{left} and {right}: {', '.join(bad)}")
        overlaps[f"{left}_vs_{right}"] = counts
    return overlaps


def write_splits(splits: Splits, folder: str | Path) -> None:
    for name, rows in splits.items():
        write_jsonl(Path(folder) / f"{name}.jsonl", (to_conversation(row) for row in rows))
