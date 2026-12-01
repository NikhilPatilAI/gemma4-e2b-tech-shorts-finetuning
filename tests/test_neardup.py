from itertools import combinations
from pathlib import Path

import pytest

from shorts_ft.data.io import read_jsonl
from shorts_ft.data.neardup import cross_split_counts, exact_pairs, jaccard, minhash_pairs, shingles

SOURCES = Path(__file__).parent / "fixtures" / "synthetic_sources.jsonl"


@pytest.fixture(scope="module")
def docs():
    return {f"{i}:{row['url']}": row["body"] for i, row in enumerate(read_jsonl(SOURCES))}


def test_shingles_ignore_case_and_punctuation():
    assert shingles("The Lamp, is ON today!", 5) == {("the", "lamp", "is", "on", "today")}


def test_short_text_becomes_one_shingle():
    assert shingles("two words", 5) == {("two", "words")}
    assert shingles("...", 5) == frozenset()


def test_jaccard():
    assert jaccard({1, 2}, {1, 2}) == 1.0
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 0.0


def test_exact_pairs_match_brute_force(docs):
    for threshold in (0.1, 0.5, 0.9):
        sets = {key: shingles(text) for key, text in docs.items()}
        expected = {
            (a, b) for a, b in combinations(sorted(docs), 2) if jaccard(sets[a], sets[b]) >= threshold
        }
        assert {(p.left, p.right) for p in exact_pairs(docs, threshold)} == expected


def test_the_planted_near_duplicate_is_found(docs):
    pairs = {(p.left, p.right) for p in exact_pairs(docs, 0.8)}
    assert ("0:https://example.invalid/v/001", "26:https://example.invalid/v/027") in pairs


def test_minhash_finds_the_same_pairs_at_a_high_threshold(docs):
    assert minhash_pairs(docs, 0.8) == exact_pairs(docs, 0.8)


def test_minhash_is_deterministic(docs):
    assert minhash_pairs(docs, 0.3) == minhash_pairs(docs, 0.3)


def test_cross_split_counts_only_count_pairs_in_different_splits():
    pairs = exact_pairs({"a": "x " * 9, "b": "x " * 9, "c": "x " * 9}, 0.9)
    assert len(pairs) == 3
    counts = cross_split_counts(pairs, {"a": "train", "b": "train", "c": "test"})
    assert counts == {"train_vs_validation": 0, "train_vs_test": 2, "validation_vs_test": 0}


@pytest.mark.parametrize("threshold", [0, -1, 1.1])
def test_bad_threshold_fails(docs, threshold):
    with pytest.raises(ValueError):
        exact_pairs(docs, threshold)
