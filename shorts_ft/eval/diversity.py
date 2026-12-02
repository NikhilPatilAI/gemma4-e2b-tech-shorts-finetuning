"""Diversity: distinct n-grams, repeated hooks, and self-BLEU.

The README admits that hooks and calls to action repeat. These numbers measure that.
"""

import math
import re
from bisect import bisect_left
from collections import Counter

_WORD = re.compile(r"[a-z0-9']+")
SMOOTHING_EPSILON = 0.1


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _grams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: list[str], n: int) -> float:
    grams = [gram for text in texts for gram in _grams(words(text), n)]
    return len(set(grams)) / len(grams) if grams else 0.0


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def duplicate_rate(texts: list[str]) -> float:
    """Share of items whose normalized text appears at least twice."""
    counts = Counter(_normalize(text) for text in texts)
    return sum(counts[_normalize(text)] > 1 for text in texts) / len(texts) if texts else 0.0


def hook_without_topic(hook: str, topic: str) -> str:
    """The hook with the topic removed, to see whether the rest of it is a fixed phrase."""
    return _normalize(re.sub(re.escape(topic.strip()), " ", hook, flags=re.IGNORECASE))


def self_bleu(texts: list[str], max_n: int = 4, groups: list | None = None) -> float:
    """Mean BLEU of each text against the texts of other groups. Higher means more alike.

    BLEU-4 with uniform weights, clipped counts against the best text of another group, method 1
    smoothing (a zero match count becomes 0.1), and the brevity penalty from the closest length in
    another group. Pass the topic as the group: style variants of one topic share a body, and
    comparing them would measure that, not repetition across topics.
    """
    groups = list(range(len(texts))) if groups is None else list(groups)
    if len(groups) != len(texts):
        raise ValueError("one group per text")
    if len(set(groups)) < 2:
        raise ValueError("self-BLEU needs texts from at least two groups")
    tokens = [words(text) for text in texts]
    best: list[dict[tuple[str, ...], tuple[int, object, int]]] = []
    for n in range(1, max_n + 1):
        per_group: dict[tuple[str, ...], dict[object, int]] = {}
        for doc, group in zip(tokens, groups, strict=True):
            for gram, count in Counter(_grams(doc, n)).items():
                seen = per_group.setdefault(gram, {})
                seen[group] = max(seen.get(group, 0), count)
        top: dict[tuple[str, ...], tuple[int, object, int]] = {}
        for gram, by_group in per_group.items():
            ranked = sorted(by_group.items(), key=lambda item: -item[1])
            top[gram] = (ranked[0][1], ranked[0][0], ranked[1][1] if len(ranked) > 1 else 0)
        best.append(top)

    scores = []
    for doc, group in zip(tokens, groups, strict=True):
        log_sum = 0.0
        for n in range(1, max_n + 1):
            counts = Counter(_grams(doc, n))
            total = sum(counts.values())
            matched = 0
            for gram, count in counts.items():
                first, owner, second = best[n - 1][gram]
                matched += min(count, second if owner == group else first)
            log_sum += math.log((matched or SMOOTHING_EPSILON) / max(total, 1))
        others = sorted(len(other) for other, g in zip(tokens, groups, strict=True) if g != group)
        position = bisect_left(others, len(doc))
        candidates = others[max(0, position - 1) : position + 1]
        closest = min(candidates, key=lambda length: (abs(length - len(doc)), length))
        if not doc:
            penalty = 0.0
        elif len(doc) > closest:
            penalty = 1.0
        else:
            penalty = math.exp(1 - closest / len(doc))
        scores.append(penalty * math.exp(log_sum / max_n))
    return sum(scores) / len(scores)
