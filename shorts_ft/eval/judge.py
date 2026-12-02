"""Pairwise LLM judge.

Each pair is judged twice with the scripts swapped. A win counts only when both orders pick the same
script. Anything else is a tie. The judge must not be a Gemma or Gemini model. Every call is saved
before the next one, so a run can stop at the budget cap and resume without paying twice.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

CRITERIA = ("hook", "structure_timing", "style", "clarity", "factual_caution")
CHOICES = ["A", "B", "tie"]
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{name: {"type": "string", "enum": CHOICES} for name in (*CRITERIA, "overall")},
        "reason": {"type": "string"},
    },
    "required": [*CRITERIA, "overall", "reason"],
    "additionalProperties": False,
}

RUBRIC = """You compare two short-form video scripts written for the same request.

Judge each criterion and pick "A", "B", or "tie":
- hook: does the first line make a viewer want to keep watching?
- structure_timing: are the beats in a clear order, and do the stated times fit how long
  the words take to say?
- style: does the script deliver the requested style, beyond repeating its name?
- clarity: could a beginner follow it?
- factual_caution: does it avoid invented facts, numbers, names, and features? Fewer
  unsupported claims is better.
Then give "overall".

Rules:
- Judge quality, not length. A longer script is not better because it is longer.
- The order of the scripts means nothing. Script A is not more likely to be better.
- Pick "tie" when neither is clearly better.
- Keep "reason" to one sentence."""


class JudgeParseError(ValueError):
    """The judge did not return a valid verdict."""


class BudgetExceeded(RuntimeError):
    """The next call could take spending past the cap."""


@dataclass(frozen=True)
class JudgeReply:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    reasoning_tokens: int = 0
    status: str = "completed"


class JudgeClient(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> JudgeReply: ...


@dataclass(frozen=True)
class Pricing:
    input_per_mtok: float
    output_per_mtok: float


@dataclass
class BudgetGuard:
    """Stops before a call that could pass the cap. The estimate for a call is the largest seen so far."""

    cap_usd: float
    pricing: Pricing
    spent_usd: float = 0.0
    largest_call_usd: float = 0.0
    calls: int = field(default=0)

    def cost(self, reply: JudgeReply) -> float:
        return (
            reply.input_tokens * self.pricing.input_per_mtok
            + reply.output_tokens * self.pricing.output_per_mtok
        ) / 1_000_000

    def check(self) -> None:
        if self.spent_usd + self.largest_call_usd > self.cap_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f} of ${self.cap_usd:.2f}")

    def charge(self, reply: JudgeReply) -> float:
        cost = self.cost(reply)
        self.spent_usd += cost
        self.largest_call_usd = max(self.largest_call_usd, cost)
        self.calls += 1
        return cost


def check_judge_family(model: str) -> None:
    lowered = model.lower()
    if "gemma" in lowered or "gemini" in lowered:
        raise ValueError(f"{model} is in the same family as the judged model. Use another family.")


def build_pairwise_prompt(request: str, script_a: str, script_b: str) -> tuple[str, str]:
    user = (
        f"Request:\n{request}\n\n<script_a>\n{script_a}\n</script_a>\n\n<script_b>\n{script_b}\n</script_b>"
    )
    return RUBRIC, user


def parse_verdict(text: str) -> dict[str, str]:
    try:
        verdict = json.loads(text)
    except json.JSONDecodeError as error:
        raise JudgeParseError("verdict is not JSON") from error
    for name in (*CRITERIA, "overall"):
        if verdict.get(name) not in CHOICES:
            raise JudgeParseError(f"{name} is missing or not one of {CHOICES}")
    return verdict


def _outcome(choice: str, focus_is_a: bool) -> str:
    if choice == "tie":
        return "tie"
    return "win" if (choice == "A") == focus_is_a else "loss"


def combine_orders(first: str, second: str) -> tuple[str, bool]:
    """first: focus system shown as A. second: focus system shown as B. Returns (outcome, agree)."""
    a, b = _outcome(first, True), _outcome(second, False)
    return (a if a == b else "tie"), a == b


def _load(cache: Path) -> dict[int, dict[str, Any]]:
    if not cache.exists():
        return {}
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["index"]: row for row in rows}


def _ask(judge: JudgeClient, guard: BudgetGuard, system: str, user: str) -> tuple[dict[str, str], JudgeReply]:
    guard.check()
    reply = judge.complete(system, user, VERDICT_SCHEMA)
    guard.charge(reply)
    return parse_verdict(reply.text), reply


def run_pairwise(
    items: list[Any],
    focus_texts: dict[int, str],
    other_texts: dict[int, str],
    judge: JudgeClient,
    guard: BudgetGuard,
    cache: Path,
) -> list[dict[str, Any]]:
    """Judge every item in both orders. Finished items are read from `cache` instead of paid again."""
    check_judge_family(judge.model)
    cache = Path(cache)
    done = _load(cache)
    for item in items:
        if item.index in done:
            continue
        first, first_reply = _ask(
            judge,
            guard,
            *build_pairwise_prompt(item.prompt, focus_texts[item.index], other_texts[item.index]),
        )
        second, second_reply = _ask(
            judge,
            guard,
            *build_pairwise_prompt(item.prompt, other_texts[item.index], focus_texts[item.index]),
        )
        outcome, agree = combine_orders(first["overall"], second["overall"])
        replies = (first_reply, second_reply)
        row = {
            "index": item.index,
            "cluster": item.cluster,
            "outcome": outcome,
            "orders_agree": agree,
            "criteria": {name: combine_orders(first[name], second[name])[0] for name in CRITERIA},
            "verdicts": [first, second],
            "input_tokens": sum(r.input_tokens for r in replies),
            "output_tokens": sum(r.output_tokens for r in replies),
            "reasoning_tokens": sum(r.reasoning_tokens for r in replies),
            "cost_usd": sum(guard.cost(r) for r in replies),
            "judge_model": first_reply.model,
        }
        with cache.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        done[item.index] = row
    return [done[item.index] for item in items]


class FoundryJudge:
    """A judge on a Microsoft Foundry deployment, through the Responses API with a strict JSON schema.

    The key is read from an environment variable and only handed to the client. It is never stored or
    printed.
    """

    def __init__(
        self,
        base_url: str,
        deployment: str,
        api_key_env: str,
        reasoning_effort: str = "low",
        max_output_tokens: int = 4000,
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:
        check_judge_family(deployment)
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"{api_key_env} is not set")
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url,
                api_key=key,
                default_headers={"api-key": key},
                timeout=timeout,
                max_retries=3,
            )
        self._client = client
        self.model = deployment
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens

    def __repr__(self) -> str:
        return f"FoundryJudge(deployment={self.model!r}, reasoning_effort={self.reasoning_effort!r})"

    def complete(self, system: str, user: str, schema: dict[str, Any], name: str = "verdict") -> JudgeReply:
        response = self._client.responses.create(
            model=self.model,
            instructions=system,
            input=user,
            text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
            reasoning={"effort": self.reasoning_effort},
            max_output_tokens=self.max_output_tokens,
            store=False,
        )
        usage = response.usage
        details = getattr(usage, "output_tokens_details", None)
        return JudgeReply(
            text=response.output_text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
            model=response.model,
            status=response.status,
        )
