"""Aggregate facts about the dataset. Nothing here returns text, titles, links, or creator names."""

import math
import re
from collections import Counter, defaultdict
from typing import Any

from shorts_ft.config import ASSISTANT_HEADER
from shorts_ft.data.parse import ReferenceScript, parse_reference
from shorts_ft.data.prepare import Row, Splits, source_key, to_conversation
from shorts_ft.training.masking import IGNORE_INDEX, HeaderNotFoundError, mask_prompt

END_OF_TURN = "<turn|>"
CONSTANT_TAGS = {"#developer", "#tech"}
MIN_COPIED_TITLE_CHARS = 10


def percentile(values: list[int], percent: float) -> int:
    """Nearest rank percentile."""
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


def length_summary(values: list[int], limit: int) -> dict[str, Any]:
    over = sum(value > limit for value in values)
    return {
        "rows": len(values),
        "min": min(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
        "mean": round(sum(values) / len(values), 2),
        "sum": sum(values),
        "limit": limit,
        "rows_over_limit": over,
        "share_over_limit": over / len(values),
    }


def _copied_title_chars(text: str, title: str) -> int:
    count = 0
    for a, b in zip(text, title, strict=False):
        if a != b:
            break
        count += 1
    return count if count >= min(MIN_COPIED_TITLE_CHARS, len(title)) else 0


def template_char_mask(answer: str, title: str) -> list[bool]:
    """True for each character that the prompt and the style template already determine.

    Not determined: the source text in the beats after the first one, and the hashtags that depend
    on the source. A title copied at the start of the second beat counts as determined.
    """
    mask = [True] * len(answer)

    def content(start: int, end: int) -> None:
        mask[start:end] = [False] * (end - start)

    for match in re.finditer(r"^(\d+)-\d+s: (.*)$", answer, re.M):
        if match[1] == "0":
            continue
        start, end = match.span(2)
        content(start + (_copied_title_chars(match[2], title) if match[1] == "3" else 0), end)
    tags = re.search(r"^HASHTAGS: (.*)$", answer, re.M)
    if tags:
        for match in re.finditer(r"\S+", tags[1]):
            if match[0] not in CONSTANT_TAGS:
                content(tags.start(1) + match.start(), tags.start(1) + match.end())
    return mask


def encode_for_training(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[str, list[int], list]:
    """Render and tokenize exactly as the training collator did: template, strip, default settings."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ).strip()
    encoded = tokenizer(text, return_offsets_mapping=True)
    return text, list(encoded["input_ids"]), list(encoded["offset_mapping"])


def answer_token_template_flags(
    text: str, offsets: list, labels: list[int], answer: str, title: str
) -> list[bool]:
    """For each trained token, True when the prompt and the style template already determine it."""
    start = text.index(ASSISTANT_HEADER) + len(ASSISTANT_HEADER)
    if text[start:] != answer + END_OF_TURN:
        raise ValueError("the chat template changed the answer text")
    determined = [True] * start + template_char_mask(answer, title) + [True] * len(END_OF_TURN)
    return [
        not any(not determined[i] and not text[i].isspace() for i in range(a, b))
        for label, (a, b) in zip(labels, offsets, strict=True)
        if label != IGNORE_INDEX
    ]


def _token_counts(row: Row, tokenizer: Any, header_ids: list[int]) -> dict[str, Any]:
    messages = to_conversation(row)["messages"]
    text, ids, offsets = encode_for_training(tokenizer, messages)
    result: dict[str, Any] = {"total": len(ids), "ends_turn": text[slice(*offsets[-1])] == END_OF_TURN}
    try:
        labels = mask_prompt(ids, [1] * len(ids), header_ids)
    except HeaderNotFoundError:
        return result | {"missing_header": True}
    flags = answer_token_template_flags(text, offsets, labels, messages[2]["content"], row["title"])
    template = sum(flags)
    return result | {
        "missing_header": False,
        "answer": len(flags),
        "template": template,
        "content": len(flags) - template,
    }


def _summarize(counts: list[dict[str, Any]], max_length: int) -> dict[str, Any]:
    complete = [item for item in counts if not item["missing_header"]]
    answer = sum(item["answer"] for item in complete)
    template = sum(item["template"] for item in complete)
    return {
        "total_tokens": length_summary([item["total"] for item in counts], max_length),
        "answer_tokens": length_summary([item["answer"] for item in complete], max_length),
        "rows_missing_assistant_header": len(counts) - len(complete),
        "rows_not_ending_with_end_of_turn": sum(not item["ends_turn"] for item in counts),
        "template_share_of_answer_tokens": {
            "answer_tokens": answer,
            "template_tokens": template,
            "content_tokens": sum(item["content"] for item in complete),
            "share": template / answer,
        },
    }


def token_report(splits: Splits, tokenizer: Any, max_length: int) -> dict[str, Any]:
    header_ids = list(tokenizer.encode(ASSISTANT_HEADER, add_special_tokens=False))
    by_split = {
        name: [_token_counts(row, tokenizer, header_ids) for row in rows] for name, rows in splits.items()
    }
    report = {name: _summarize(counts, max_length) for name, counts in by_split.items()}
    report["all"] = _summarize([item for counts in by_split.values() for item in counts], max_length)
    return report


def training_log_check(tokens: dict[str, Any], training_record: dict[str, Any]) -> dict[str, Any]:
    """Compare the measured train tokens with what the trainer counted during the one epoch run.

    Equal totals mean the same rows, tokenizer, and chat template, and that nothing was truncated.
    """
    measured = tokens["train"]["total_tokens"]["sum"]
    logged = int(training_record["metrics"]["evaluations_on_validation"][-1]["num_tokens"])
    return {
        "train_tokens_measured": measured,
        "train_tokens_logged": logged,
        "equal": measured == logged,
    }


def _parsed(row: Row) -> ReferenceScript:
    return parse_reference(to_conversation(row)["messages"][2]["content"])


def bodies_by_source(rows: list[Row]) -> dict[str, str]:
    return {source_key(row): _parsed(row).body for row in rows}


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?][\"')\]]?$", text.strip()))


def corpus_facts(rows: list[Row]) -> dict[str, Any]:
    parsed = [_parsed(row) for row in rows]
    bodies: dict[str, set[str]] = defaultdict(set)
    styles: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    platform: dict[str, str] = {}
    variants: Counter[str] = Counter()
    engagement: dict[str, set[int]] = defaultdict(set)
    for row, script in zip(rows, parsed, strict=True):
        key = source_key(row)
        bodies[key].add(script.body)
        platform[key] = row["source"]["platform"]
        variants[key] += 1
        engagement[row["script_type"]].add(int(row["source"]["engagement"]))
        style = styles[row["script_type"]]
        style["hook_prefix"].add(script.hook.removesuffix(row["title"]))
        style["payoff"].add(script.payoff)
        style["cta"].add(script.cta)
    return {
        "rows": len(rows),
        "sources": len(bodies),
        "distinct_bodies": len({body for group in bodies.values() for body in group}),
        "sources_where_all_styles_share_one_body": sum(len(group) == 1 for group in bodies.values()),
        "sources_by_platform": dict(sorted(Counter(platform.values()).items())),
        "rows_by_platform": dict(sorted(Counter(r["source"]["platform"] for r in rows).items())),
        "variants_per_source": {str(k): v for k, v in sorted(Counter(variants.values()).items())},
        "creators": len({row["source"]["creator"] for row in rows}),
        "distinct_strings_per_style": {
            name: {part: len(values) for part, values in parts.items()}
            for name, parts in sorted(styles.items())
        },
        "distinct_visual_direction_values": len({row.get("visual_direction") for row in rows}),
        "distinct_target_length_lines": len(
            {
                line
                for row in rows
                for line in to_conversation(row)["messages"][1]["content"].splitlines()
                if line.startswith("Target length:")
            }
        ),
        "rows_where_first_beat_repeats_hook": sum(s.beats[0].text == s.hook for s in parsed),
        "rows_ending_before_50_seconds": sum(s.beats[-1].end < 50 for s in parsed),
        "rows_whose_last_beat_is_an_unfinished_sentence": sum(
            not _ends_sentence(s.beats[-1].text) for s in parsed
        ),
        "rows_with_caption_marks": sum(
            bool(re.search(r"\[[A-Za-z ]+\]|&amp;|&gt;|>>", row["script"])) for row in rows
        ),
        "rows_with_empty_top_comments_label": sum("Top comments:" in row["script"] for row in rows),
        "distinct_hashtag_sets": len({s.hashtags for s in parsed}),
        "answer_words": length_summary([len(row["script"].split()) for row in rows], 10**9)["mean"],
    }


def split_facts(splits: Splits) -> dict[str, Any]:
    facts: dict[str, Any] = {"splits": {}}
    creators = {name: {row["source"]["creator"] for row in rows} for name, rows in splits.items()}
    prompts = {
        name: {to_conversation(row)["messages"][1]["content"] for row in rows}
        for name, rows in splits.items()
    }
    for name, rows in splits.items():
        platform = {source_key(row): row["source"]["platform"] for row in rows}
        facts["splits"][name] = {
            "rows": len(rows),
            "sources": len(platform),
            "sources_by_platform": dict(sorted(Counter(platform.values()).items())),
            "styles": dict(sorted(Counter(row["script_type"] for row in rows).items())),
            "rows_ending_before_50_seconds": sum(_parsed(row).beats[-1].end < 50 for row in rows),
        }
    others = [name for name in splits if name != "train"]
    facts["creators_shared_with_train"] = {
        name: {"shared": len(creators[name] & creators["train"]), "of": len(creators[name])}
        for name in others
    }
    facts["prompts_shared_with_train"] = {name: len(prompts[name] & prompts["train"]) for name in others}
    return facts


def style_separability(splits: Splits, seed: int) -> dict[str, Any]:
    """Can a simple classifier tell the styles apart, with and without the template strings?

    Trained on train, scored on validation. The test split is not used.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    train_y = [row["script_type"] for row in splits["train"]]
    valid_y = [row["script_type"] for row in splits["validation"]]

    def score(view: Any) -> dict[str, int]:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        train_x = vectorizer.fit_transform([view(row) for row in splits["train"]])
        model = LogisticRegression(max_iter=2000, random_state=seed).fit(train_x, train_y)
        predicted = model.predict(vectorizer.transform([view(row) for row in splits["validation"]]))
        correct = sum(a == b for a, b in zip(predicted, valid_y, strict=True))
        return {"correct": int(correct), "rows": len(valid_y)}

    return {
        "full_text": score(lambda row: row["script"]),
        "body_only": score(lambda row: _parsed(row).body),
        "largest_class_rows": max(Counter(valid_y).values()),
        "trained_on": "train",
        "scored_on": "validation",
    }
