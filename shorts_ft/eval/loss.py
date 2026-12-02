"""Loss, perplexity, and token accuracy on the reference answers, split into template and content.

The rows are rendered, tokenized, and masked exactly as in training. Two averages are reported. The
token pooled one weights every token equally. The row mean one averages per row, which is what the
trainer logged with an evaluation batch size of 1.
"""

import math
from dataclasses import dataclass
from typing import Any

from shorts_ft.config import ASSISTANT_HEADER
from shorts_ft.data.report import answer_token_template_flags, encode_for_training
from shorts_ft.training.masking import IGNORE_INDEX, mask_prompt


@dataclass(frozen=True)
class ScoringRow:
    input_ids: list[int]
    positions: list[int]
    template: list[bool]


def prepare_scoring_row(tokenizer: Any, conversation: dict[str, Any], topic: str) -> ScoringRow:
    messages = conversation["messages"]
    text, ids, offsets = encode_for_training(tokenizer, messages)
    header = list(tokenizer.encode(ASSISTANT_HEADER, add_special_tokens=False))
    labels = mask_prompt(ids, [1] * len(ids), header)
    positions = [i for i, label in enumerate(labels) if label != IGNORE_INDEX]
    flags = answer_token_template_flags(text, offsets, labels, messages[2]["content"], topic)
    return ScoringRow(input_ids=ids, positions=positions, template=flags)


def aggregate_row(index: int, nll: list[float], correct: list[bool], template: list[bool]) -> dict[str, Any]:
    if not len(nll) == len(correct) == len(template):
        raise ValueError("nll, correct, and template must have one value per answer token")
    row: dict[str, Any] = {"index": index}
    for prefix, keep in (("", lambda t: True), ("template_", bool), ("content_", lambda t: not t)):
        chosen = [i for i, flag in enumerate(template) if keep(flag)]
        row[f"{prefix}tokens"] = len(chosen)
        row[f"{prefix}nll"] = sum(nll[i] for i in chosen)
        row[f"{prefix}correct"] = sum(bool(correct[i]) for i in chosen)
    return row


def summarize_losses(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def part(prefix: str) -> dict[str, float]:
        tokens = sum(row[f"{prefix}tokens"] for row in rows)
        return {
            "tokens": tokens,
            "loss": sum(row[f"{prefix}nll"] for row in rows) / tokens,
            "accuracy": sum(row[f"{prefix}correct"] for row in rows) / tokens,
        }

    everything = part("")
    return {
        "rows": len(rows),
        "all": everything | {"perplexity": math.exp(everything["loss"])},
        "template": part("template_"),
        "content": part("content_"),
        "row_mean": {
            "loss": sum(row["nll"] / row["tokens"] for row in rows) / len(rows),
            "accuracy": sum(row["correct"] / row["tokens"] for row in rows) / len(rows),
        },
    }


def score_conversations(
    model: Any, tokenizer: Any, conversations: list[dict[str, Any]], topics: list[str]
) -> list[dict[str, Any]]:
    """Forward pass per row on the GPU. Returns one aggregate per row, never text."""
    import torch

    model.eval()
    rows = []
    for index, (conversation, topic) in enumerate(zip(conversations, topics, strict=True)):
        prepared = prepare_scoring_row(tokenizer, conversation, topic)
        ids = torch.tensor([prepared.input_ids], device=model.device)
        positions = torch.tensor(prepared.positions, device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            # The logit at position p - 1 predicts the token at position p.
            log_probs = logits[0, positions - 1].float().log_softmax(dim=-1)
            targets = ids[0, positions]
            nll = -log_probs.gather(1, targets[:, None])[:, 0]
            correct = log_probs.argmax(dim=-1) == targets
        rows.append(aggregate_row(index, nll.tolist(), correct.tolist(), prepared.template))
    return rows
