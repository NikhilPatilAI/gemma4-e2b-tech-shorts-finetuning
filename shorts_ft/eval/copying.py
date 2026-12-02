"""Word for word copying from the training captions.

The training targets are copied captions, so a fine-tuned model may repeat them. These numbers
count 8-word sequences in a generated body that also appear in a train reference body.
"""

from typing import Any

from shorts_ft.eval.diversity import words


def _grams(text: str, n: int) -> list[tuple[str, ...]]:
    tokens = words(text)
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def ngram_index(texts: list[str], n: int = 8) -> set[tuple[str, ...]]:
    return {gram for text in texts for gram in _grams(text, n)}


def copy_stats(texts: list[str], index: set[tuple[str, ...]], n: int = 8) -> list[dict[str, Any]]:
    results = []
    for text in texts:
        flags = [gram in index for gram in _grams(text, n)]
        longest = run = 0
        for flag in flags:
            run = run + 1 if flag else 0
            longest = max(longest, run)
        results.append(
            {
                "copied_share": sum(flags) / len(flags) if flags else 0.0,
                "longest_copied_words": longest + n - 1 if longest else 0,
            }
        )
    return results
