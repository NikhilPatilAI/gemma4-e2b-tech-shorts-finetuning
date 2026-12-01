from pathlib import Path

import pytest

from shorts_ft.config import STYLES
from shorts_ft.data.io import read_jsonl
from shorts_ft.prompts import SYSTEM_PROMPT, build_messages, build_user_prompt

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_chat.jsonl"


def test_prompt_matches_the_trained_on_layout():
    row = read_jsonl(FIXTURE)[0]
    built = build_user_prompt("SYNTHETIC topic one", "proof_first_explainer")
    assert built == row["messages"][1]["content"]


def test_topic_is_trimmed():
    assert "Topic: a topic\n" in build_user_prompt("  a topic \n", "founder_story")


@pytest.mark.parametrize("style", STYLES)
def test_every_style_is_accepted(style):
    assert f"Style: {style}\n" in build_user_prompt("t", style)


def test_unknown_style_fails():
    with pytest.raises(ValueError, match="style"):
        build_user_prompt("t", "haiku")


def test_empty_topic_fails():
    with pytest.raises(ValueError, match="topic"):
        build_user_prompt("   ", "founder_story")


def test_messages_are_system_then_user():
    messages = build_messages("t", "founder_story")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
