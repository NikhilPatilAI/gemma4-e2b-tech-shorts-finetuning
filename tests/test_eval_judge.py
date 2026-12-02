import json
from types import SimpleNamespace

import pytest

from shorts_ft.eval.judge import (
    CRITERIA,
    VERDICT_SCHEMA,
    BudgetExceeded,
    BudgetGuard,
    FoundryJudge,
    JudgeParseError,
    JudgeReply,
    Pricing,
    build_pairwise_prompt,
    check_judge_family,
    combine_orders,
    parse_verdict,
    run_pairwise,
)


def verdict(choice="A"):
    return json.dumps({**{name: choice for name in CRITERIA}, "overall": choice, "reason": "short"})


class FakeJudge:
    model = "fake-judge"

    def __init__(self, choose):
        self.choose = choose
        self.calls = []

    def complete(self, system, user, schema):
        self.calls.append(user)
        return JudgeReply(
            text=verdict(self.choose(user)), input_tokens=1000, output_tokens=200, model=self.model
        )


def test_schema_is_strict():
    assert VERDICT_SCHEMA["additionalProperties"] is False
    assert set(VERDICT_SCHEMA["required"]) == set(VERDICT_SCHEMA["properties"])
    for name in (*CRITERIA, "overall"):
        assert VERDICT_SCHEMA["properties"][name]["enum"] == ["A", "B", "tie"]


def test_prompt_shows_both_scripts_and_hides_which_model_wrote_them():
    system, user = build_pairwise_prompt("Topic: X\nStyle: founder_story", "script one", "script two")
    assert "script one" in user and "script two" in user and "founder_story" in user
    for word in ("adapter", "fine-tuned", "base model", "Gemma"):
        assert word.lower() not in (system + user).lower()
    for criterion in CRITERIA:
        assert criterion in system


@pytest.mark.parametrize(
    ("first", "second", "outcome", "agree"),
    [
        ("A", "B", "win", True),  # adapter was A first, then B: both orders pick the adapter
        ("B", "A", "loss", True),
        ("tie", "tie", "tie", True),
        ("A", "A", "tie", False),  # position bias: always picks A
        ("A", "tie", "tie", False),
    ],
)
def test_combine_orders(first, second, outcome, agree):
    assert combine_orders(first, second) == (outcome, agree)


def test_parse_verdict_rejects_bad_output():
    assert parse_verdict(verdict("B"))["overall"] == "B"
    with pytest.raises(JudgeParseError):
        parse_verdict("not json")
    with pytest.raises(JudgeParseError):
        parse_verdict(json.dumps({"overall": "A"}))
    with pytest.raises(JudgeParseError):
        parse_verdict(verdict("C"))


@pytest.mark.parametrize("name", ["gemma-3-27b", "Gemini-2.5-pro", "my-GEMMA-judge"])
def test_judge_from_the_same_family_is_refused(name):
    with pytest.raises(ValueError):
        check_judge_family(name)


def test_other_judges_are_allowed():
    check_judge_family("gpt-6-sol")


def test_budget_guard_stops_before_the_cap():
    guard = BudgetGuard(cap_usd=0.05, pricing=Pricing(input_per_mtok=10.0, output_per_mtok=50.0))
    reply = JudgeReply(text="", input_tokens=1000, output_tokens=200, model="m")
    assert guard.cost(reply) == pytest.approx(0.02)
    guard.charge(reply)
    guard.check()
    guard.charge(reply)
    with pytest.raises(BudgetExceeded):
        guard.check()  # the next call could cost 0.02 more and pass 0.05
    assert guard.spent_usd == pytest.approx(0.04)


def items_and_texts():
    items = [SimpleNamespace(index=i, cluster=f"c{i // 2}", prompt=f"Topic: t{i}") for i in range(4)]
    adapter = {i: f"adapter text {i}" for i in range(4)}
    other = {i: f"other text {i}" for i in range(4)}
    return items, adapter, other


def test_pairwise_run_uses_both_orders_and_caches(tmp_path):
    items, adapter, other = items_and_texts()
    judge = FakeJudge(lambda user: "A" if user.index("adapter text") < user.index("other text") else "B")
    guard = BudgetGuard(cap_usd=10, pricing=Pricing(1, 1))
    cache = tmp_path / "judge.jsonl"
    results = run_pairwise(items, adapter, other, judge, guard, cache)
    assert len(judge.calls) == 8
    assert [r["outcome"] for r in results] == ["win"] * 4
    assert all(r["orders_agree"] for r in results)
    again = FakeJudge(lambda user: "B")
    assert [r["outcome"] for r in run_pairwise(items, adapter, other, again, guard, cache)] == ["win"] * 4
    assert again.calls == []


def test_position_biased_judge_gives_only_ties(tmp_path):
    items, adapter, other = items_and_texts()
    results = run_pairwise(
        items, adapter, other, FakeJudge(lambda user: "A"), BudgetGuard(10, Pricing(1, 1)), tmp_path / "j"
    )
    assert {r["outcome"] for r in results} == {"tie"}
    assert not any(r["orders_agree"] for r in results)


def test_budget_stop_keeps_finished_items(tmp_path):
    items, adapter, other = items_and_texts()
    cache = tmp_path / "judge.jsonl"
    guard = BudgetGuard(cap_usd=0.0035, pricing=Pricing(1, 1))  # 0.0012 per call
    with pytest.raises(BudgetExceeded):
        run_pairwise(items, adapter, other, FakeJudge(lambda u: "A"), guard, cache)
    saved = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 1
    assert saved[0]["cost_usd"] == pytest.approx(0.0024)


class FakeResponses:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(
            input_tokens=11, output_tokens=7, output_tokens_details=SimpleNamespace(reasoning_tokens=3)
        )
        return SimpleNamespace(output_text=verdict("tie"), usage=usage, model="gpt-6-sol", status="completed")


def test_foundry_client_sends_a_strict_schema_and_reads_usage(monkeypatch):
    monkeypatch.setenv("TEST_JUDGE_KEY", "secret-value")
    responses = FakeResponses()
    judge = FoundryJudge(
        base_url="https://example.invalid/openai/v1",
        deployment="gpt-6-sol",
        api_key_env="TEST_JUDGE_KEY",
        client=SimpleNamespace(responses=responses),
    )
    reply = judge.complete("system text", "user text", VERDICT_SCHEMA)
    sent = responses.kwargs
    assert sent["model"] == "gpt-6-sol"
    assert sent["instructions"] == "system text" and sent["input"] == "user text"
    assert sent["text"]["format"] == {
        "type": "json_schema",
        "name": "verdict",
        "schema": VERDICT_SCHEMA,
        "strict": True,
    }
    assert sent["store"] is False
    assert (reply.input_tokens, reply.output_tokens, reply.reasoning_tokens) == (11, 7, 3)
    assert "secret-value" not in repr(judge)


def test_foundry_client_needs_the_key_variable(monkeypatch):
    monkeypatch.delenv("MISSING_JUDGE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISSING_JUDGE_KEY"):
        FoundryJudge("https://example.invalid", "gpt-6-sol", "MISSING_JUDGE_KEY", client=object())


def test_resume_after_a_stop_between_orders_pays_only_for_the_missing_call(tmp_path):
    items, adapter, other = items_and_texts()
    cache = tmp_path / "judge.jsonl"
    first = FakeJudge(lambda user: "A")
    # 0.0012 per call: three calls fit under 0.004, the fourth would not.
    with pytest.raises(BudgetExceeded):
        run_pairwise(items, adapter, other, first, BudgetGuard(0.004, Pricing(1, 1)), cache)
    assert len(first.calls) == 3
    second = FakeJudge(lambda user: "A")
    run_pairwise(items, adapter, other, second, BudgetGuard(10, Pricing(1, 1)), cache)
    assert len(second.calls) == 5  # the second order of item 1, then two calls each for items 2 and 3
