"""Near duplicate detection on word 5-grams.

With about 1,200 documents the exact answer is cheap, so `exact_pairs` is the reported number.
`minhash_pairs` is the method that would scale. The report runs both and compares them.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Set
from dataclasses import dataclass
from itertools import combinations

Shingle = tuple[str, ...]


@dataclass(frozen=True, order=True)
class Pair:
    left: str
    right: str
    score: float


def shingles(text: str, size: int = 5) -> frozenset[Shingle]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words:
        return frozenset()
    if len(words) < size:
        return frozenset({tuple(words)})
    return frozenset(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def jaccard(left: Set, right: Set) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _check(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")


def exact_pairs(docs: dict[str, str], threshold: float, size: int = 5) -> list[Pair]:
    """Every pair with Jaccard similarity at or above the threshold."""
    _check(threshold)
    sets = {key: shingles(text, size) for key, text in docs.items()}
    index: dict[Shingle, list[str]] = defaultdict(list)
    for key in sorted(sets):
        for shingle in sets[key]:
            index[shingle].append(key)
    candidates = {pair for keys in index.values() for pair in combinations(keys, 2)}
    scored = (Pair(a, b, jaccard(sets[a], sets[b])) for a, b in candidates)
    return sorted(pair for pair in scored if pair.score >= threshold)


def minhash_pairs(
    docs: dict[str, str], threshold: float, size: int = 5, num_perm: int = 128, seed: int = 1
) -> list[Pair]:
    """Find candidates with MinHash LSH, then keep the ones whose exact Jaccard passes."""
    _check(threshold)
    from datasketch import MinHash, MinHashLSH

    sets = {key: shingles(text, size) for key, text in docs.items()}
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    hashes = {}
    for key in sorted(sets):
        if not sets[key]:
            continue
        sketch = MinHash(num_perm=num_perm, seed=seed)
        for shingle in sorted(sets[key]):
            sketch.update(" ".join(shingle).encode("utf-8"))
        hashes[key] = sketch
        lsh.insert(key, sketch)
    candidates = {
        (min(key, other), max(key, other))
        for key, sketch in hashes.items()
        for other in lsh.query(sketch)
        if other != key
    }
    scored = (Pair(a, b, jaccard(sets[a], sets[b])) for a, b in candidates)
    return sorted(pair for pair in scored if pair.score >= threshold)


def cross_split_counts(pairs: list[Pair], split_of: dict[str, str]) -> dict[str, int]:
    found = Counter(frozenset((split_of[pair.left], split_of[pair.right])) for pair in pairs)
    names = ("train", "validation", "test")
    return {f"{a}_vs_{b}": found[frozenset((a, b))] for a, b in combinations(names, 2)}
