import json
import re
import subprocess
from pathlib import Path

import pytest

from shorts_ft.config import ASSISTANT_HEADER
from shorts_ft.data.build import build_corpus
from shorts_ft.data.io import read_jsonl
from shorts_ft.data.prepare import make_splits, to_conversation
from shorts_ft.data.report import (
    corpus_facts,
    length_summary,
    percentile,
    split_facts,
    style_separability,
    template_char_mask,
    token_report,
    training_log_check,
)
from shorts_ft.gitinfo import DirtyTreeError, clean_head_sha

SOURCES = Path(__file__).parent / "fixtures" / "synthetic_sources.jsonl"


class WordTokenizer:
    """Stand-in tokenizer: one token per word or symbol. It copies the Gemma turn markers."""

    pattern = re.compile(r"<\|turn>|<turn\|>|<bos>|\w+|[^\w\s]|\n")

    def __init__(self):
        self.vocab = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, enable_thinking) == (False, False)
        text = "<bos>"
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            text += f"<|turn>{role}\n{message['content']}<turn|>\n"
        return text + (ASSISTANT_HEADER if add_generation_prompt else "")

    def ids(self, text):
        return [self.vocab.setdefault(m.group(), len(self.vocab)) for m in self.pattern.finditer(text)]

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return self.ids(text)

    def __call__(self, text, return_offsets_mapping=False):
        result = {"input_ids": self.ids(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [m.span() for m in self.pattern.finditer(text)]
        return result


@pytest.fixture(scope="module")
def splits():
    rows = build_corpus(read_jsonl(SOURCES), target=120).rows
    return make_splits(rows, validation_rows=20, test_rows=20, seed=42)


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert [percentile(values, p) for p in (0, 50, 95, 99, 100)] == [1, 50, 95, 99, 100]
    assert percentile([7], 50) == 7


def test_length_summary_counts_rows_over_the_limit():
    summary = length_summary([10, 20, 30, 40], limit=25)
    assert summary["rows"] == 4
    assert (summary["min"], summary["max"], summary["mean"], summary["sum"]) == (10, 40, 25.0, 100)
    assert (summary["rows_over_limit"], summary["share_over_limit"]) == (2, 0.5)


def test_a_row_exactly_at_the_limit_is_not_truncated():
    assert length_summary([25], limit=25)["rows_over_limit"] == 0


def test_template_mask_marks_labels_hook_payoff_and_cta_but_not_the_body(splits):
    row = splits["train"][0]
    answer = to_conversation(row)["messages"][2]["content"]
    mask = template_char_mask(answer, row["title"])
    assert len(mask) == len(answer)

    def covered(part):
        start = answer.index(part)
        return all(mask[start : start + len(part)])

    assert covered("HOOK: ")
    assert covered(row["hook"])
    assert covered("PAYOFF: ")
    assert covered("\nCTA: ")
    beat = re.search(r"^10-20s: (.*)$", answer, re.M)
    assert covered("10-20s: ")
    assert not any(mask[beat.start(1) : beat.end(1)])


def test_template_mask_counts_the_copied_title_as_determined():
    answer = (
        "HOOK: P: My invented title\n\nSCRIPT:\n0-3s: P: My invented title\n"
        "3-10s: My invented title. New words here.\n10-20s: More words.\nPAYOFF: X.\nCTA: Y.\n\n"
        "HASHTAGS: #ai #developer #tech"
    )
    mask = template_char_mask(answer, "My invented title")
    copied = answer.index("3-10s: ") + len("3-10s: ")
    assert all(mask[copied : copied + len("My invented title")])
    new = answer.index("New words")
    assert not any(mask[new : new + len("New words here.")])
    assert not any(mask[answer.index("#ai") : answer.index("#ai") + 3])
    assert all(mask[answer.index("#developer") :])


def test_token_report_totals_add_up(splits):
    report = token_report(splits, WordTokenizer(), max_length=1024)
    assert report["all"]["total_tokens"]["rows"] == 120
    assert report["all"]["total_tokens"]["rows_over_limit"] == 0
    assert report["all"]["rows_missing_assistant_header"] == 0
    assert report["all"]["rows_not_ending_with_end_of_turn"] == 0
    share = report["all"]["template_share_of_answer_tokens"]
    assert share["template_tokens"] + share["content_tokens"] == share["answer_tokens"]
    assert 0 < share["share"] < 1
    for name in ("train", "validation", "test"):
        assert report[name]["total_tokens"]["rows"] == len(splits[name])


def test_token_report_flags_truncation(splits):
    report = token_report(splits, WordTokenizer(), max_length=50)
    assert report["all"]["total_tokens"]["rows_over_limit"] == 120
    assert report["all"]["total_tokens"]["share_over_limit"] == 1.0


def test_training_log_check_compares_the_totals(splits):
    report = token_report(splits, WordTokenizer(), max_length=1024)
    total = report["train"]["total_tokens"]["sum"]

    def record(logged):
        steps = [{"step": 1, "num_tokens": 5.0}, {"step": 2, "num_tokens": float(logged)}]
        return {"metrics": {"evaluations_on_validation": steps}}

    good = training_log_check(report, record(total))
    assert good == {"train_tokens_measured": total, "train_tokens_logged": total, "equal": True}
    assert training_log_check(report, record(total + 1))["equal"] is False


def test_corpus_facts_describe_the_template(splits):
    facts = corpus_facts([row for rows in splits.values() for row in rows])
    assert facts["rows"] == 120
    assert facts["sources"] == 28
    assert facts["distinct_bodies"] == 28
    assert facts["sources_where_all_styles_share_one_body"] == 28
    assert facts["distinct_visual_direction_values"] == 1
    assert facts["sources_by_platform"] == {"reddit": 4, "youtube_shorts": 24}
    for values in facts["distinct_strings_per_style"].values():
        assert values == {"hook_prefix": 1, "payoff": 1, "cta": 1}


def test_split_facts_count_styles_platforms_and_creators(splits):
    facts = split_facts(splits)
    assert sum(sum(part["styles"].values()) for part in facts["splits"].values()) == 120
    assert facts["creators_shared_with_train"]["test"]["of"] >= 1
    assert facts["prompts_shared_with_train"] == {"validation": 0, "test": 0}


def test_styles_are_separable_only_through_the_template(splits):
    result = style_separability(splits, seed=42)
    assert result["full_text"]["correct"] == result["full_text"]["rows"] == 20
    assert result["body_only"]["correct"] < result["body_only"]["rows"] / 2


def test_report_holds_no_text_from_the_rows(splits):
    rows = [row for part in splits.values() for row in part]
    dumped = json.dumps([corpus_facts(rows), split_facts(splits)])
    for row in rows:
        assert row["title"] not in dumped
        assert row["source"]["url"] not in dumped
        assert row["source"]["creator"] not in dumped


def make_repo(path):
    for args in (
        ["init", "-q"],
        ["config", "user.email", "t@example.invalid"],
        ["config", "user.name", "t"],
        ["commit", "-q", "--allow-empty", "-m", "x"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def test_clean_head_sha_needs_a_clean_tree(tmp_path):
    repo = make_repo(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", clean_head_sha(repo))
    (repo / "new.py").write_text("x", encoding="utf-8")
    with pytest.raises(DirtyTreeError):
        clean_head_sha(repo)
