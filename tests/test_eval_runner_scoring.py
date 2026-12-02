import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from shorts_ft.data.build import build_corpus
from shorts_ft.data.io import read_jsonl
from shorts_ft.data.parse import parse_reference
from shorts_ft.data.prepare import to_conversation
from shorts_ft.eval.arms import template_script
from shorts_ft.eval.copying import ngram_index
from shorts_ft.eval.items import eval_items
from shorts_ft.eval.runner import read_outputs, run_model_arm, write_fixed_arm
from shorts_ft.eval.scoring import compare_arms, score_arm, score_judge, train_index_and_classifiers

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_chat.jsonl"
SOURCES = Path(__file__).parent / "fixtures" / "synthetic_sources.jsonl"


def train_rows():
    """Training rows built by the real builder, so they carry the real style strings."""
    return [to_conversation(row) for row in build_corpus(read_jsonl(SOURCES), target=120).rows]


@pytest.fixture
def items():
    return eval_items(read_jsonl(FIXTURE))


class FakeModel:
    def __init__(self):
        self.adapter_on = True
        self.seen = []

    @contextmanager
    def disable_adapter(self):
        self.adapter_on = False
        try:
            yield
        finally:
            self.adapter_on = True


def fake_generate(model, processor, batch, decoding):
    model.seen.append((model.adapter_on, len(batch)))
    return [{"text": f"out {m[1]['content'][-6:]}", "new_tokens": 5, "stopped": True} for m in batch]


def test_base_arms_run_with_the_adapter_switched_off(tmp_path, items):
    model = FakeModel()
    run_model_arm(items, "base", tmp_path / "base.jsonl", model, None, batch_size=4, generate=fake_generate)
    run_model_arm(
        items, "adapter", tmp_path / "adapter.jsonl", model, None, batch_size=4, generate=fake_generate
    )
    assert [on for on, _ in model.seen] == [False] * 3 + [True] * 3
    assert [size for _, size in model.seen] == [4, 4, 2] * 2


def test_runs_resume_without_repeating_finished_items(tmp_path, items):
    model = FakeModel()
    out = tmp_path / "adapter.jsonl"
    run_model_arm(items[:4], "adapter", out, model, None, batch_size=8, generate=fake_generate)
    run_model_arm(items, "adapter", out, model, None, batch_size=8, generate=fake_generate)
    assert [size for _, size in model.seen] == [4, 6]
    rows = read_outputs(out)
    assert sorted(rows) == list(range(10))
    assert rows[3]["style"] == items[3].style and rows[3]["arm"] == "adapter"


def test_fixed_arms_need_no_model(tmp_path, items):
    write_fixed_arm(items, "template", tmp_path / "template.jsonl")
    write_fixed_arm(items, "reference", tmp_path / "reference.jsonl")
    assert read_outputs(tmp_path / "template.jsonl")[0]["text"] == template_script(items[0])
    assert read_outputs(tmp_path / "reference.jsonl")[0]["text"] == items[0].reference


@pytest.fixture
def scored(tmp_path, items):
    train_index, full, body = train_index_and_classifiers(train_rows(), seed=0)
    outputs = {}
    for arm in ("template", "reference"):
        write_fixed_arm(items, arm, tmp_path / f"{arm}.jsonl")
        outputs[arm] = read_outputs(tmp_path / f"{arm}.jsonl")
    outputs["empty"] = {
        item.index: {"text": "I cannot help.", "stopped": False, "new_tokens": 640} for item in items
    }
    return {
        arm: score_arm(items, out, train_index, full, body, n_boot=200, seed=0)
        for arm, out in outputs.items()
    }, items


def test_template_arm_gets_perfect_format_and_style_from_the_template_alone(scored):
    results, _ = scored
    template = results["template"]
    assert template["format"]["strict_pass"]["point"] == 1.0
    assert template["style"]["full_text_match"]["point"] == 1.0
    assert template["template_strings"]["hook_prefix"]["point"] == 1.0


def test_copying_counts_runs_shared_with_the_train_index(tmp_path, items):
    _, full, body = train_index_and_classifiers(train_rows(), seed=0)
    index = ngram_index([parse_reference(item.reference).body for item in items], 8)
    for arm in ("reference", "template"):
        write_fixed_arm(items, arm, tmp_path / f"{arm}.jsonl")
    reference = score_arm(items, read_outputs(tmp_path / "reference.jsonl"), index, full, body, n_boot=200)
    template = score_arm(items, read_outputs(tmp_path / "template.jsonl"), index, full, body, n_boot=200)
    assert reference["copying"]["rows_with_copied_8gram"]["point"] == 1.0
    assert template["copying"]["rows_with_copied_8gram"]["point"] == 0.0


def test_unusable_output_scores_zero_and_counts_as_cut_off(scored):
    results, _ = scored
    empty = results["empty"]
    assert empty["format"]["strict_pass"]["point"] == 0.0
    assert empty["format"]["lenient_pass"]["point"] == 0.0
    assert empty["hit_token_limit"]["point"] == 1.0


def test_scores_carry_cluster_counts_and_no_text(scored):
    results, items = scored
    dumped = json.dumps(results)
    assert results["template"]["format"]["strict_pass"]["clusters"] == 2
    for item in items:
        assert item.topic not in dumped
        assert item.reference not in dumped


def test_compare_arms_gives_paired_differences(tmp_path, items):
    write_fixed_arm(items, "template", tmp_path / "t.jsonl")
    template = read_outputs(tmp_path / "t.jsonl")
    empty = {item.index: {"text": "nothing", "stopped": True, "new_tokens": 3} for item in items}
    train_index, full, body = train_index_and_classifiers(train_rows(), seed=0)
    diff = compare_arms(items, template, empty, train_index, full, body, n_boot=200, seed=0)
    assert diff["strict_pass"]["point"] == 1.0
    assert diff["lenient_pass"]["point"] == 1.0


def test_judge_scores_use_both_order_agreement(items):
    judged = [
        {"index": item.index, "cluster": item.cluster, "outcome": "win" if item.index < 6 else "tie",
         "orders_agree": item.index < 6, "criteria": {"hook": "win"}, "cost_usd": 0.01}
        for item in items
    ]  # fmt: skip
    summary = score_judge(judged, n_boot=200, seed=0)
    assert summary["overall"]["win"]["point"] == pytest.approx(0.6)
    assert summary["orders_agree"]["point"] == pytest.approx(0.6)
    assert summary["cost_usd"] == pytest.approx(0.1)
    assert summary["criteria"]["hook"]["win"]["point"] == 1.0
