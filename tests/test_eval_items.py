from pathlib import Path

import pytest

from shorts_ft.config import STYLES
from shorts_ft.data.io import read_jsonl
from shorts_ft.data.styles import STYLE_SPECS
from shorts_ft.eval.arms import ARMS, FORMAT_GUIDE, MODEL_ARMS, arm_messages, template_script
from shorts_ft.eval.format_check import check_format
from shorts_ft.eval.items import cluster_id, eval_items
from shorts_ft.eval.style import template_usage

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_chat.jsonl"


@pytest.fixture
def items():
    return eval_items(read_jsonl(FIXTURE))


def test_items_read_topic_style_and_target(items):
    assert len(items) == 10
    assert {item.style for item in items} == set(STYLES)
    assert {item.target_seconds for item in items} == {50}
    assert [item.index for item in items] == list(range(10))


def test_style_variants_of_a_topic_share_one_cluster(items):
    assert len({item.cluster for item in items}) == 2
    assert cluster_id(" Some Topic ") == cluster_id("some topic")


def test_base_and_adapter_get_the_exact_training_prompt(items):
    row = read_jsonl(FIXTURE)[3]["messages"]
    for arm in ("base", "adapter"):
        assert arm_messages(items[3], arm) == row[:2]


def test_prompted_baseline_only_adds_the_format_guide(items):
    messages = arm_messages(items[0], "base_prompted")
    assert messages[0] == arm_messages(items[0], "base")[0]
    assert messages[1]["content"] == items[0].prompt + "\n\n" + FORMAT_GUIDE


def test_format_guide_describes_the_layout_but_not_the_template_strings():
    for spec in STYLE_SPECS:
        assert spec.hook_prefix not in FORMAT_GUIDE
        assert spec.cta not in FORMAT_GUIDE


def test_template_baseline_passes_the_strict_format_with_no_source_content(items):
    for item in items:
        text = template_script(item)
        assert check_format(text, item.target_seconds).strict_pass
        assert all(template_usage(text, item.style).values())
        assert "invented" not in text.lower()


def test_arm_lists_are_consistent():
    assert set(MODEL_ARMS) < set(ARMS)
    assert {"template", "reference"} <= set(ARMS)
    with pytest.raises(ValueError):
        arm_messages(None, "template")
