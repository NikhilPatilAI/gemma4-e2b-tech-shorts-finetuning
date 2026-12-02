"""Evaluation items read from a split file."""

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from shorts_ft.eval.format_check import requested_seconds


@dataclass(frozen=True)
class EvalItem:
    index: int
    cluster: str
    topic: str
    style: str
    system: str
    prompt: str
    reference: str
    target_seconds: int


def cluster_id(topic: str) -> str:
    """Rows with the same topic come from one source, so they form one cluster for the bootstrap."""
    return hashlib.sha256(topic.strip().casefold().encode("utf-8")).hexdigest()[:12]


def _field(prompt: str, name: str) -> str:
    match = re.search(rf"^{name}: (.*)$", prompt, re.MULTILINE)
    if match is None:
        raise ValueError(f"prompt has no {name} line")
    return match[1].strip()


def eval_items(conversations: list[dict[str, Any]]) -> list[EvalItem]:
    items = []
    for index, conversation in enumerate(conversations):
        system, prompt, reference = (message["content"] for message in conversation["messages"])
        target = requested_seconds(prompt)
        if target is None:
            raise ValueError(f"row {index} has no target length")
        topic = _field(prompt, "Topic")
        items.append(
            EvalItem(
                index=index,
                cluster=cluster_id(topic),
                topic=topic,
                style=_field(prompt, "Style"),
                system=system,
                prompt=prompt,
                reference=reference,
                target_seconds=target,
            )
        )
    return items
