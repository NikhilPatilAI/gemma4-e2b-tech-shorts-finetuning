import math

import pytest

from shorts_ft.data.styles import STYLE_SPECS
from shorts_ft.eval.copying import copy_stats, ngram_index
from shorts_ft.eval.diversity import distinct_n, duplicate_rate, hook_without_topic, self_bleu
from shorts_ft.eval.style import StyleClassifier, body_text, template_usage
from shorts_ft.eval.timing import WORDS_PER_SECOND, timing_stats

GOOD = (
    "HOOK: Prefix: Invented topic\n\nSCRIPT:\n0-3s: Prefix: Invented topic\n3-10s: one two three four.\n"
    "10-20s: five six seven.\n20-35s: eight nine.\n35-50s: ten.\nPAYOFF: Pay.\nCTA: Act.\n\n"
    "HASHTAGS: #developer #tech"
)


# timing


def test_timing_counts_spoken_beat_words():
    stats = timing_stats(GOOD, 50)
    assert stats["words"] == 3 + 10  # the hook beat plus four content beats
    assert stats["estimated_seconds"] == pytest.approx(13 / WORDS_PER_SECOND)
    assert stats["stated_seconds"] == 50
    assert stats["estimated_within_20_percent"] is False


def test_timing_without_beats_uses_the_whole_text_without_hashtags():
    stats = timing_stats("word " * 125 + "#a #b", 50)
    assert stats["words"] == 125
    assert stats["stated_seconds"] is None
    assert stats["estimated_within_20_percent"] is True


# style


def style_rows(view_text):
    rows, labels = [], []
    for spec in STYLE_SPECS[:4]:
        for topic in range(6):
            body = f"invented content number {topic} about pretend things"
            rows.append(view_text(spec, topic, body))
            labels.append(spec.name)
    return rows, labels


def test_style_classifier_learns_the_template_but_not_the_body():
    def scripted(spec, topic, body):
        return (
            f"HOOK: {spec.hook_prefix} T{topic}\n\nSCRIPT:\n0-3s: {spec.hook_prefix} T{topic}\n"
            f"3-10s: {body}\n10-20s: {body}\nPAYOFF: {spec.payoff}\nCTA: {spec.cta}"
        )

    texts, labels = style_rows(scripted)
    full = StyleClassifier(body_only=False, seed=0).fit(texts, labels)
    body = StyleClassifier(body_only=True, seed=0).fit(texts, labels)
    assert full.accuracy(texts, labels) == 1.0
    assert body.accuracy(texts, labels) <= 0.5


def test_body_text_drops_the_beat_that_repeats_the_hook():
    assert body_text(GOOD) == "one two three four. five six seven. eight nine. ten."


def test_template_usage_detects_copied_strings():
    spec = STYLE_SPECS[0]
    copied = f"HOOK: {spec.hook_prefix} topic\n\nPAYOFF: {spec.payoff}\nCTA: {spec.cta}"
    assert template_usage(copied, spec.name) == {"hook_prefix": True, "payoff": True, "cta": True}
    assert template_usage(GOOD, spec.name) == {"hook_prefix": False, "payoff": False, "cta": False}


# diversity


def test_distinct_n():
    assert distinct_n(["a b c", "a b d"], 1) == pytest.approx(4 / 6)
    assert distinct_n(["a b c", "a b d"], 2) == pytest.approx(3 / 4)
    assert distinct_n([""], 2) == 0.0


def test_duplicate_rate_counts_every_member_of_a_repeated_group():
    assert duplicate_rate(["A  x", "a x", "b", "c"]) == 0.5


def test_hook_without_topic_removes_the_title():
    assert hook_without_topic("Wow: My Invented Title", "my invented title") == "wow:"


def test_self_bleu_is_one_for_identical_texts_and_low_for_different_ones():
    same = ["the cat sat on the warm mat today"] * 3
    assert self_bleu(same) == pytest.approx(1.0)
    different = ["alpha beta gamma delta epsilon", "zeta eta theta iota kappa", "lambda mu nu xi omicron"]
    assert self_bleu(different) < 0.05


def test_self_bleu_matches_a_hand_computed_value():
    texts = ["a b c d", "a b c e"]
    # Each text vs the other: 1-gram 3/4, 2-gram 2/3, 3-gram 1/2, 4-gram 0 (smoothed to 0.1/1).
    expected = math.exp((math.log(3 / 4) + math.log(2 / 3) + math.log(1 / 2) + math.log(0.1)) / 4)
    assert self_bleu(texts) == pytest.approx(expected)


# copying


def test_copy_stats_find_long_word_for_word_runs():
    train = ["one two three four five six seven eight nine ten eleven"]
    index = ngram_index(train, 8)
    stats = copy_stats(["zero one two three four five six seven eight nine x"], index, 8)
    assert stats[0]["copied_share"] == pytest.approx(2 / 4)
    assert stats[0]["longest_copied_words"] == 9
    assert copy_stats(["nothing here at all"], index, 8)[0] == {
        "copied_share": 0.0,
        "longest_copied_words": 0,
    }


def test_self_bleu_ignores_texts_from_the_same_group():
    texts = ["a b c d e f", "a b c d e f", "v w x y z q"]
    assert self_bleu(texts) > 0.5  # the two identical texts match each other
    assert self_bleu(texts, groups=["t1", "t1", "t2"]) < 0.05  # only other topics count


def test_self_bleu_needs_two_groups():
    with pytest.raises(ValueError):
        self_bleu(["a b", "c d"], groups=["t", "t"])
