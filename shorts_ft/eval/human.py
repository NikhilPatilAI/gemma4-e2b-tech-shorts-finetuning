"""Blind human check: a random sample of pairs, shown without labels and in random order."""

import random
from collections import Counter
from typing import Any

OUTCOMES = ("win", "tie", "loss")


def make_blind_pairs(
    items: list[Any],
    first_texts: dict[int, str],
    second_texts: dict[int, str],
    first_name: str,
    second_name: str,
    n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (pairs to show, answer key). Keep the key out of sight until rating is done."""
    rng = random.Random(seed)
    pairs, key = [], []
    for number, item in enumerate(rng.sample(items, n)):
        texts = [(first_name, first_texts[item.index]), (second_name, second_texts[item.index])]
        if rng.random() < 0.5:
            texts.reverse()
        pairs.append({"pair": number, "prompt": item.prompt, "A": texts[0][1], "B": texts[1][1]})
        key.append({"pair": number, "index": item.index, "A": texts[0][0], "B": texts[1][0]})
    return pairs, key


def _kappa(first: list[str], second: list[str]) -> float:
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    a_counts, b_counts = Counter(first), Counter(second)
    expected = sum(a_counts[c] * b_counts[c] for c in OUTCOMES) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score_human(
    ratings: dict[int, str], key: list[dict[str, Any]], focus: str, judge_outcomes: dict[int, str]
) -> dict[str, Any]:
    """Outcomes from the focus system's side, and agreement with the judge on the same items."""
    human: dict[int, str] = {}
    for entry in key:
        rating = ratings.get(entry["pair"])
        if rating is None:
            continue
        if rating not in ("A", "B", "tie"):
            raise ValueError(f"pair {entry['pair']}: rating must be A, B, or tie")
        human[entry["index"]] = "tie" if rating == "tie" else ("win" if entry[rating] == focus else "loss")
    shared = [index for index in human if index in judge_outcomes]
    result: dict[str, Any] = {
        "rated": len(human),
        "counts": {name: sum(o == name for o in human.values()) for name in OUTCOMES},
    }
    if shared:
        mine = [human[i] for i in shared]
        theirs = [judge_outcomes[i] for i in shared]
        result["agreement_with_judge"] = {
            "agree": sum(a == b for a, b in zip(mine, theirs, strict=True)),
            "of": len(shared),
            "cohen_kappa": _kappa(mine, theirs),
        }
    return result
