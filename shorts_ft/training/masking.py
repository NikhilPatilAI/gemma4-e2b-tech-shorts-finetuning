"""Completion-only masking. Pure Python, so it can be tested without torch."""

from collections.abc import Sequence

IGNORE_INDEX = -100


class HeaderNotFoundError(ValueError):
    """The assistant header, or the answer after it, is missing from a row."""


def find_subsequence(sequence: Sequence[int], pattern: Sequence[int]) -> int | None:
    if not pattern:
        raise ValueError("pattern is empty")
    pattern = list(pattern)
    for start in range(len(sequence) - len(pattern) + 1):
        if list(sequence[start : start + len(pattern)]) == pattern:
            return start
    return None


def mask_prompt(
    input_ids: Sequence[int],
    attention_mask: Sequence[int],
    header_ids: Sequence[int],
) -> list[int]:
    """Return labels where the prompt, the header, and the padding are ignored by the loss."""
    start = find_subsequence(input_ids, header_ids)
    if start is None:
        raise HeaderNotFoundError("assistant header was truncated or not found")
    answer_start = start + len(header_ids)
    labels = [
        token if index >= answer_start and attention_mask[index] else IGNORE_INDEX
        for index, token in enumerate(input_ids)
    ]
    if all(label == IGNORE_INDEX for label in labels):
        raise HeaderNotFoundError("no answer token is left after the assistant header")
    return labels
