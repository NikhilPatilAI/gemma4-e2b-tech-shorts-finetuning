"""Numbers in the docs must come from a results file."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_REPORT = ROOT / "results" / "data_report_2026-12-01.json"


def of(part, whole):
    return f"{part:,} of {whole:,}"


def data_claims():
    m = json.loads(DATA_REPORT.read_text(encoding="utf-8"))["metrics"]
    corpus, tokens, splits = m["corpus"], m["tokens"], m["splits"]["splits"]
    sep, verbatim, log = m["style_separability"], m["verbatim"], m["training_log_check"]
    share = tokens["all"]["template_share_of_answer_tokens"]
    total = tokens["all"]["total_tokens"]
    rebuilt = m["rebuild_from_raw_today"]
    claims = [
        f"{corpus['rows']:,} rows built from {corpus['sources']:,} sources",
        f"{corpus['sources_by_platform']['youtube_shorts']:,} sources are YouTube Shorts",
        f"{corpus['sources_by_platform']['reddit']} are Reddit posts",
        f"{of(total['rows_over_limit'], total['rows'])} rows are longer than 1,024 tokens",
        f"The longest has {total['max']}",
        f"| {m['funnel']['records_loaded_at_build']:,} |",
        f"the other {m['funnel']['records_loaded_at_build'] - corpus['sources']} records",
        f"grown to {m['raw_file_today']['records_loaded']:,} records",
        f"drops {m['raw_file_today']['rejected_not_english_or_too_short']} records",
        f"the {corpus['variants_per_source']['5']} most viewed sources",
        f"{of(corpus['sources_where_all_styles_share_one_body'], corpus['sources'])} sources",
        f"gets {of(sep['full_text']['correct'], sep['full_text']['rows'])} validation rows right",
        f"body only it gets {of(sep['body_only']['correct'], sep['body_only']['rows'])}",
        f"the largest class has {sep['largest_class_rows']} rows",
        f"{of(verbatim['found_word_for_word_in_source'], verbatim['distinct_beats'])} distinct beats",
        f"{of(share['template_tokens'], share['answer_tokens'])} answer tokens ({100 * share['share']:.2f}%)",
        f"{of(corpus['rows_ending_before_50_seconds'], corpus['rows'])} scripts end before 50 seconds",
        f"{of(corpus['rows_whose_last_beat_is_an_unfinished_sentence'], corpus['rows'])} scripts end in",
        f"{corpus['rows_with_caption_marks']} hold caption marks",
        f"{corpus['rows_with_empty_top_comments_label']} hold an empty",
        f"{corpus['distinct_hashtag_sets']} distinct hashtag sets",
        f"The test split is {splits['test']['sources']} topics",
        f"has {of(splits['test']['styles']['listicle_breakdown'], splits['test']['rows'])} test rows",
        f"{log['train_tokens_measured']:,} tokens, and the trainer logged the same "
        f"{log['train_tokens_logged']:,} tokens",
        f"{rebuilt['identical']:,} of {rebuilt['rows']:,} identical rows",
        f"has {m['raw_file_today']['records_with_encoding_damage']} records with encoding damage",
    ]
    for name, key in (("test", "19"), ("validation", "25")):
        part = m["splits"]["creators_shared_with_train"][name]
        assert str(part["of"]) == key
        claims.append(f"{part['shared']} of the {part['of']} {name} creators")
    for name, part in splits.items():
        p = part["sources_by_platform"]
        claims.append(
            f"| {name.capitalize()} | {part['rows']:,} | {part['sources']:,} "
            f"| {p['youtube_shorts']:,} | {p['reddit']} |"
        )
        t = tokens[name]["total_tokens"]
        claims.append(
            f"| {name.capitalize()} | {t['p50']} | {t['p99']} | {t['max']} "
            f"| {of(t['rows_over_limit'], t['rows'])} |"
        )
    for threshold, part in m["near_duplicates"]["thresholds"].items():
        crossing = sum(part["pairs_exact_crossing_splits"].values())
        claims.append(f"| {threshold} or more | {part['pairs_exact']} | {crossing} |")
    return claims


@pytest.mark.parametrize("claim", data_claims())
def test_data_page_numbers_match_the_results_file(claim):
    page = " ".join((ROOT / "DATA.md").read_text(encoding="utf-8").split())
    assert claim in page
