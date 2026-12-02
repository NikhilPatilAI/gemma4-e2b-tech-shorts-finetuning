import math
from pathlib import Path

import pytest

from shorts_ft.data.io import read_jsonl
from shorts_ft.eval.loss import aggregate_row, prepare_scoring_row, summarize_losses

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_chat.jsonl"


def test_scoring_row_labels_only_the_answer(word_tokenizer):
    conversation = read_jsonl(FIXTURE)[0]
    row = prepare_scoring_row(word_tokenizer, conversation, "SYNTHETIC topic one")
    first = row.positions[0]
    # The token before the first label is the newline that ends the assistant header.
    assert row.input_ids[first - 1] == word_tokenizer.vocab["\n"]
    assert row.positions == list(range(first, len(row.input_ids)))
    assert len(row.template) == len(row.positions)
    assert 0 < sum(row.template) < len(row.template)


def test_body_tokens_are_content_and_labels_are_template(word_tokenizer):
    conversation = read_jsonl(FIXTURE)[0]
    row = prepare_scoring_row(word_tokenizer, conversation, "SYNTHETIC topic one")
    words = [word for word, _ in sorted(word_tokenizer.vocab.items(), key=lambda kv: kv[1])]
    by_position = {
        p: (words[row.input_ids[p]], flag) for p, flag in zip(row.positions, row.template, strict=True)
    }
    flags = {}
    for word, flag in by_position.values():
        flags.setdefault(word, set()).add(flag)
    assert flags["sorts"] == {False}  # source text
    assert flags["PAYOFF"] == {True}
    assert flags["<turn|>"] == {True}


def test_summary_matches_hand_computed_values():
    rows = [
        aggregate_row(0, [1.0, 1.0], [True, False], [True, False]),
        aggregate_row(1, [3.0], [True], [False]),
    ]
    summary = summarize_losses(rows)
    assert summary["all"]["loss"] == pytest.approx(5 / 3)
    assert summary["all"]["perplexity"] == pytest.approx(math.exp(5 / 3))
    assert summary["all"]["accuracy"] == pytest.approx(2 / 3)
    assert summary["row_mean"] == pytest.approx({"loss": 2.0, "accuracy": 0.75})
    assert summary["template"] == pytest.approx({"tokens": 1, "loss": 1.0, "accuracy": 1.0})
    assert summary["content"] == pytest.approx({"tokens": 2, "loss": 2.0, "accuracy": 0.5})
    assert summary["rows"] == 2


def test_aggregate_row_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        aggregate_row(0, [1.0], [True, False], [True])
