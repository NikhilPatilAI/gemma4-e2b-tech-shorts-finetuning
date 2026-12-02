from types import SimpleNamespace

import pytest

from shorts_ft.eval.grounding import (
    CLAIMS_SCHEMA,
    build_claims_prompt,
    grounding_messages,
    load_topics,
    summarize_claims,
)
from shorts_ft.eval.human import make_blind_pairs, score_human


def test_blind_pairs_are_reproducible_and_mix_positions():
    items = [SimpleNamespace(index=i, cluster=f"c{i}", prompt=f"p{i}") for i in range(40)]
    first = {i: f"adapter {i}" for i in range(40)}
    second = {i: f"base {i}" for i in range(40)}
    pairs, key = make_blind_pairs(items, first, second, "adapter", "base", n=30, seed=3)
    assert len(pairs) == len(key) == 30
    assert (pairs, key) == make_blind_pairs(items, first, second, "adapter", "base", n=30, seed=3)
    assert {k["A"] for k in key} == {"adapter", "base"}
    for pair in pairs:
        assert set(pair) == {"pair", "prompt", "A", "B"}


def test_human_score_counts_wins_and_agreement_with_the_judge():
    key = [
        {"pair": 0, "index": 0, "A": "adapter", "B": "base"},
        {"pair": 1, "index": 1, "A": "base", "B": "adapter"},
        {"pair": 2, "index": 2, "A": "adapter", "B": "base"},
        {"pair": 3, "index": 3, "A": "base", "B": "adapter"},
    ]
    ratings = {0: "A", 1: "B", 2: "tie", 3: "A"}  # adapter wins, adapter wins, tie, base wins
    judge = {0: "win", 1: "tie", 2: "tie", 3: "loss"}
    score = score_human(ratings, key, "adapter", judge)
    assert score["counts"] == {"win": 2, "tie": 1, "loss": 1}
    assert score["agreement_with_judge"]["agree"] == 3
    assert score["agreement_with_judge"]["of"] == 4
    assert -1 <= score["agreement_with_judge"]["cohen_kappa"] <= 1


def test_human_score_rejects_unknown_ratings():
    with pytest.raises(ValueError):
        score_human({0: "maybe"}, [{"pair": 0, "index": 0, "A": "adapter", "B": "base"}], "adapter", {})


def test_grounding_topics_are_complete():
    topics = load_topics()
    assert len(topics) == 30
    assert len({t["id"] for t in topics}) == 30
    for topic in topics:
        assert 3 <= len(topic["facts"]) <= 5
        assert all(10 < len(fact) < 200 for fact in topic["facts"])


def test_the_two_conditions_differ_only_by_the_fact_brief():
    topic = load_topics()[0]
    plain = grounding_messages(topic, with_facts=False)
    briefed = grounding_messages(topic, with_facts=True)
    assert plain[0] == briefed[0]
    assert briefed[1]["content"].startswith(plain[1]["content"])
    for fact in topic["facts"]:
        assert fact in briefed[1]["content"]
        assert fact not in plain[1]["content"]


def test_claims_prompt_always_shows_the_brief():
    topic = load_topics()[1]
    _system, user = build_claims_prompt(topic, "some script")
    for fact in topic["facts"]:
        assert fact in user
    assert "some script" in user
    assert CLAIMS_SCHEMA["additionalProperties"] is False


def test_claim_summary():
    claims = [
        {"text": "a", "label": "supported"},
        {"text": "b", "label": "unsupported"},
        {"text": "c", "label": "contradicted"},
        {"text": "d", "label": "common_knowledge"},
    ]
    assert summarize_claims(claims) == {
        "claims": 4,
        "supported": 1,
        "common_knowledge": 1,
        "unsupported": 1,
        "contradicted": 1,
        "flagged": 2,
        "has_flagged": True,
    }


def test_grounding_items_and_message_builders():
    from shorts_ft.eval.grounding import grounding_items, messages_for

    items = grounding_items()
    assert [item.index for item in items] == list(range(30))
    assert items[0].cluster == items[0].topic_id == load_topics()[0]["id"]
    with_brief = messages_for("with")(items[0], "adapter")
    without = messages_for("without")(items[0], "adapter")
    assert with_brief == grounding_messages(items[0].topic, True)
    assert without == grounding_messages(items[0].topic, False)
    with pytest.raises(ValueError):
        messages_for("maybe")
