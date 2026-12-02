"""Does a short fact brief reduce unsupported claims?

30 topics, each with a few stable textbook facts. Each model writes one script per topic with and
without the brief. The judge sees the brief in both cases, lists every factual claim, and labels it.
Only the brief differs between the two prompts.
"""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from shorts_ft.prompts import build_messages

TOPICS_PATH = Path(__file__).with_name("grounding_topics.json")
GROUNDING_STYLE = "proof_first_explainer"
LABELS = ["supported", "common_knowledge", "unsupported", "contradicted"]

CLAIMS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "label": {"type": "string", "enum": LABELS}},
                "required": ["text", "label"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

CLAIMS_RUBRIC = """You check a short technology video script for factual claims.

List every factual claim the script makes about technology, products, people, numbers, or events.
Skip opinions, advice, and calls to action. Label each claim:
- supported: the fact brief states it or directly implies it.
- common_knowledge: not in the brief, but a basic fact that is widely known and true.
- unsupported: not in the brief and not common knowledge, or cannot be checked. Invented names,
  numbers, features, and quotes belong here.
- contradicted: the brief or common knowledge says it is false.
Use the brief as the reference even if the script was written without seeing it."""


def load_topics(path: Path = TOPICS_PATH) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["topics"]


def grounding_messages(topic: dict[str, Any], with_facts: bool) -> list[dict[str, str]]:
    messages = build_messages(topic["topic"], GROUNDING_STYLE)
    if with_facts:
        brief = "\n".join(f"- {fact}" for fact in topic["facts"])
        messages[1]["content"] += (
            f"\n\nVerified facts:\n{brief}\nUse only these facts for any technical claim."
        )
    return messages


def build_claims_prompt(topic: dict[str, Any], script: str) -> tuple[str, str]:
    brief = "\n".join(f"- {fact}" for fact in topic["facts"])
    user = f"Topic: {topic['topic']}\n\nFact brief:\n{brief}\n\n<script>\n{script}\n</script>"
    return CLAIMS_RUBRIC, user


def parse_claims(text: str) -> list[dict[str, str]]:
    claims = json.loads(text)["claims"]
    if any(claim.get("label") not in LABELS for claim in claims):
        raise ValueError("unknown claim label")
    return claims


def summarize_claims(claims: list[dict[str, str]]) -> dict[str, Any]:
    counts = Counter(claim["label"] for claim in claims)
    flagged = counts["unsupported"] + counts["contradicted"]
    return {
        "claims": len(claims),
        **{label: counts[label] for label in LABELS},
        "flagged": flagged,
        "has_flagged": flagged > 0,
    }


def grounding_items() -> list[SimpleNamespace]:
    """One item per topic. The topic id is the cluster, because each topic is one independent unit."""
    return [
        SimpleNamespace(index=k, cluster=topic["id"], topic_id=topic["id"], topic=topic)
        for k, topic in enumerate(load_topics())
    ]


def messages_for(condition: str) -> Callable[[Any, str], list[dict[str, str]]]:
    """Message builder for the runner. condition is "with" or "without" the fact brief."""
    if condition not in ("with", "without"):
        raise ValueError("condition must be 'with' or 'without'")
    return lambda item, arm: grounding_messages(item.topic, condition == "with")
