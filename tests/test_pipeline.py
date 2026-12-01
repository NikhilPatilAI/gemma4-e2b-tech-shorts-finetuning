"""Data pipeline tests. They run on tests/fixtures/synthetic_sources.jsonl, which is invented text."""

import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from shorts_ft.config import STYLES
from shorts_ft.data.build import build_corpus, build_script, chunk_sentences, is_englishish
from shorts_ft.data.chat import validate_chat_row
from shorts_ft.data.io import read_jsonl, read_jsonl_with_rejects, sha256_file
from shorts_ft.data.normalize import clean_text, normalized_hash
from shorts_ft.data.parse import ReferenceParseError, parse_reference
from shorts_ft.data.prepare import (
    LeakageError,
    choose_groups,
    clean_rows,
    make_splits,
    to_conversation,
    verify_splits,
    write_splits,
)
from shorts_ft.data.styles import STYLE_SPECS

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "tests" / "fixtures" / "synthetic_sources.jsonl"
VAL = TEST = 20


@pytest.fixture(scope="module")
def sources():
    return read_jsonl(SOURCES)


@pytest.fixture(scope="module")
def corpus(sources):
    return build_corpus(sources, target=120)


@pytest.fixture(scope="module")
def splits(corpus):
    return make_splits(corpus.rows, validation_rows=VAL, test_rows=TEST, seed=42)


# cleaning


def test_source_fixture_is_labelled_synthetic(sources):
    assert all(row["title"].startswith("SYNTHETIC") for row in sources)
    assert all(row["url"].startswith("https://example.invalid/") for row in sources)


def test_clean_text_fixes_spacing_and_removes_links():
    assert clean_text("  a \n\n b\thttps://x.test/y?z=1  c ") == "a b c"


@pytest.mark.parametrize(
    ("bad", "good"),
    [
        ("â€™", "'"),
        ("â€˜", "'"),
        ("â€œ", '"'),
        ("â€“", "-"),
        ("â€”", "-"),
        ("â€¦", "..."),
        ("â€", '"'),
        ("Â", ""),
    ],
)
def test_every_encoding_fix_works(bad, good):
    # The old script replaced the two character prefix too early, so dashes and dots were never fixed.
    assert clean_text(f"x{bad}y") == f"x{good}y"


def test_clean_text_limit_and_empty_values():
    assert clean_text("abcdef", 3) == "abc"
    assert clean_text(None) == ""


def test_normalized_hash_ignores_case_and_spacing():
    assert normalized_hash("A  b\nC") == normalized_hash("a b c")
    assert normalized_hash("a b c") != normalized_hash("a b d")


def test_englishish_rejects_short_and_non_english_text():
    assert is_englishish("The invented lamp is on the desk and it works for the pretend team.")
    assert not is_englishish("too short")
    assert not is_englishish("Это выдуманный текст для проверки. " * 5)


def test_chunks_use_sentences_then_fall_back_to_word_windows():
    sentences = " ".join(f"Sentence number {i} is long enough to keep." for i in range(6))
    assert chunk_sentences(sentences, 4) == [f"Sentence number {i} is long enough to keep." for i in range(4)]
    words = " ".join(f"word{i}" for i in range(80))
    chunks = chunk_sentences(words, 4)
    assert len(chunks) == 4
    assert " ".join(chunks) == words
    assert chunk_sentences("", 4) == []


# building


def test_styles_match_the_config():
    assert tuple(style.name for style in STYLE_SPECS) == STYLES


def test_a_style_changes_only_the_hook_prefix_payoff_and_cta(sources):
    scripts = [parse_reference(build_script(sources[0], style)["script"]) for style in STYLE_SPECS]
    assert len({script.body for script in scripts}) == 1
    for script, style in zip(scripts, STYLE_SPECS, strict=True):
        assert script.hook == f"{style.hook_prefix} {sources[0]['title']}"
        assert script.payoff == style.payoff
        assert script.cta == style.cta


def test_first_beat_repeats_the_hook(sources):
    script = parse_reference(build_script(sources[0], STYLE_SPECS[0])["script"])
    assert script.beats[0].text == script.hook
    assert [(b.start, b.end) for b in script.beats] == [(0, 3), (3, 10), (10, 20), (20, 35), (35, 50)]


def test_corpus_counts_explain_every_source(sources, corpus):
    counts = corpus.counts
    assert counts["records_loaded"] == len(sources) == 31
    assert counts["rejected_not_english_or_too_short"] == 2
    assert counts["sources_eligible"] == 28
    assert counts["duplicate_variants_dropped"] == len(STYLE_SPECS)
    assert counts["variants_built"] == 28 * len(STYLE_SPECS)
    assert counts["rows_selected"] == len(corpus.rows) == 120


def test_selection_covers_every_source_before_adding_styles(corpus):
    first = [row["script_type"] for row in corpus.rows[:28]]
    assert first == ["proof_first_explainer"] * 28
    assert corpus.rows[-1]["script_type"] == "listicle_breakdown"


def test_last_style_goes_to_the_most_viewed_sources(corpus):
    listicle = [r["source"]["engagement"] for r in corpus.rows if r["script_type"] == "listicle_breakdown"]
    everything = sorted({(r["source"]["engagement"], r["source"]["url"]) for r in corpus.rows}, reverse=True)
    assert listicle == [engagement for engagement, _ in everything[: len(listicle)]]


def test_too_few_rows_is_an_error(sources):
    with pytest.raises(ValueError, match="only"):
        build_corpus(sources[:2], target=120)


def test_ids_are_unique_and_do_not_depend_on_the_process():
    code = (
        "from shorts_ft.data.build import build_corpus\n"
        "from shorts_ft.data.io import read_jsonl\n"
        f"rows = build_corpus(read_jsonl({str(SOURCES)!r}), target=120).rows\n"
        "print(' '.join(row['id'] for row in rows))\n"
    )
    outputs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True
        )
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]
    ids = outputs[0].split()
    assert len(ids) == len(set(ids)) == 120


# rejecting bad rows


def test_lenient_reader_reports_bad_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{broken\n\n[1]\n{"a": 2}\n', encoding="utf-8")
    rows, rejects = read_jsonl_with_rejects(path)
    assert rows == [{"a": 1}, {"a": 2}]
    assert rejects == [(2, "not valid JSON"), (4, "not a JSON object")]


def test_clean_rows_keeps_good_rows(corpus):
    result = clean_rows(corpus.rows)
    assert result.kept == corpus.rows
    assert sum(result.rejected.values()) == 0


@pytest.mark.parametrize("field", ["id", "title", "script_type", "script", "source"])
def test_clean_rows_rejects_missing_and_empty_fields(corpus, field):
    missing = copy.deepcopy(corpus.rows[0])
    del missing[field]
    empty = copy.deepcopy(corpus.rows[1])
    empty[field] = {} if field == "source" else "  "
    result = clean_rows([missing, empty, corpus.rows[2]])
    assert result.kept == [corpus.rows[2]]
    assert result.rejected == {f"missing {field}": 1, f"empty {field}": 1}


def test_clean_rows_rejects_unknown_style_and_duplicates(corpus):
    good = corpus.rows[0]
    unknown = {**corpus.rows[1], "script_type": "haiku"}
    same_id = {**corpus.rows[2], "id": good["id"]}
    same_script = {**corpus.rows[3], "script": "  " + good["script"].upper()}
    result = clean_rows([good, unknown, same_id, same_script])
    assert result.kept == [good]
    assert result.rejected == {"unknown style": 1, "duplicate id": 1, "duplicate script": 1}


# conversations


def test_every_conversation_is_valid(corpus):
    for row in corpus.rows:
        validate_chat_row(to_conversation(row))


def test_visual_direction_is_removed(corpus):
    assert all("visual_direction" in row for row in corpus.rows)
    for row in corpus.rows:
        text = json.dumps(to_conversation(row))
        assert "visual_direction" not in text.lower()
        assert row["visual_direction"] not in text


def test_answer_ends_with_hashtags(corpus):
    answer = to_conversation(corpus.rows[0])["messages"][2]["content"]
    assert answer.splitlines()[-1] == "HASHTAGS: " + " ".join(corpus.rows[0]["hashtags"])


# splitting


def test_split_sizes_are_exact(splits):
    assert {name: len(rows) for name, rows in splits.items()} == {"train": 80, "validation": 20, "test": 20}


def test_no_source_url_is_shared(splits):
    urls = {name: {row["source"]["url"] for row in rows} for name, rows in splits.items()}
    assert not urls["train"] & urls["validation"]
    assert not urls["train"] & urls["test"]
    assert not urls["validation"] & urls["test"]


def test_no_script_is_shared(splits):
    scripts = {name: {normalized_hash(row["script"]) for row in rows} for name, rows in splits.items()}
    assert not scripts["train"] & scripts["validation"]
    assert not scripts["train"] & scripts["test"]
    assert not scripts["validation"] & scripts["test"]


def test_no_row_is_lost_or_added(corpus, splits):
    assert sorted(r["id"] for rows in splits.values() for r in rows) == sorted(r["id"] for r in corpus.rows)


def test_verify_splits_passes_and_reports_zero_overlap(splits):
    overlaps = verify_splits(splits)
    assert len(overlaps) == 3
    assert all(value == 0 for pair in overlaps.values() for value in pair.values())


def test_verify_splits_catches_a_planted_source_leak(splits):
    leaked = copy.deepcopy(splits)
    row = copy.deepcopy(leaked["train"][0])
    row["script"] += " changed"
    leaked["test"].append(row)
    with pytest.raises(LeakageError, match="shared_sources"):
        verify_splits(leaked)


def test_verify_splits_catches_a_planted_script_leak(splits):
    leaked = copy.deepcopy(splits)
    row = copy.deepcopy(leaked["train"][0])
    row["source"]["url"] = "https://example.invalid/other"
    leaked["test"].append(row)
    with pytest.raises(LeakageError, match="shared_scripts"):
        verify_splits(leaked)


def test_same_seed_gives_identical_files(tmp_path, corpus):
    for name in ("a", "b"):
        write_splits(make_splits(corpus.rows, validation_rows=VAL, test_rows=TEST, seed=42), tmp_path / name)
    for split in ("train", "validation", "test"):
        assert sha256_file(tmp_path / "a" / f"{split}.jsonl") == sha256_file(
            tmp_path / "b" / f"{split}.jsonl"
        )


def test_input_order_does_not_change_group_membership(corpus):
    shuffled = corpus.rows[:]
    random.Random(1).shuffle(shuffled)
    first = make_splits(corpus.rows, validation_rows=VAL, test_rows=TEST, seed=42)
    second = make_splits(shuffled, validation_rows=VAL, test_rows=TEST, seed=42)
    for name in first:
        assert {r["source"]["url"] for r in first[name]} == {r["source"]["url"] for r in second[name]}


def test_different_seed_gives_a_different_split(corpus):
    first = make_splits(corpus.rows, validation_rows=VAL, test_rows=TEST, seed=42)
    second = make_splits(corpus.rows, validation_rows=VAL, test_rows=TEST, seed=43)
    assert {r["id"] for r in first["test"]} != {r["id"] for r in second["test"]}


def test_rows_without_a_url_are_grouped_by_platform_and_title(corpus):
    rows = copy.deepcopy(corpus.rows)
    for row in rows:
        row["source"]["url"] = ""
    splits = make_splits(rows, validation_rows=VAL, test_rows=TEST, seed=42)
    titles = {name: {row["title"] for row in part} for name, part in splits.items()}
    assert not titles["train"] & titles["test"]


def test_choose_groups_fails_when_the_size_is_impossible():
    groups = [("a", [{}] * 4), ("b", [{}] * 4)]
    with pytest.raises(ValueError, match="6 rows"):
        choose_groups(groups, 6, random.Random(0))


# parsing


def test_parse_reference_reads_all_parts(corpus):
    row = corpus.rows[0]
    parsed = parse_reference(to_conversation(row)["messages"][2]["content"])
    assert parsed.hook == row["hook"]
    assert parsed.hashtags == tuple(row["hashtags"])
    assert parsed.body == " ".join(beat.text for beat in parsed.beats[1:])


@pytest.mark.parametrize("missing", ["HOOK: ", "SCRIPT:", "PAYOFF: ", "CTA: "])
def test_parse_reference_rejects_a_missing_part(corpus, missing):
    with pytest.raises(ReferenceParseError):
        parse_reference(corpus.rows[0]["script"].replace(missing, "X", 1))


# command line


def run_script(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def test_prepare_script_end_to_end(tmp_path, corpus):
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in corpus.rows) + "{broken\n", encoding="utf-8")
    out = tmp_path / "out"
    done = run_script(
        "scripts/prepare_data.py", "--input", str(source), "--output-dir", str(out),
        "--validation-rows", "20", "--test-rows", "20",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    report = json.loads((out / "prepare_report.json").read_text(encoding="utf-8"))
    assert report["rejected"] == {"not valid JSON": 1}
    assert report["rows"] == {"train": 80, "validation": 20, "test": 20}
    assert set(report["sha256"]) == {"train", "validation", "test"}
    assert (out / "test.jsonl").exists()


def test_prepare_script_refuses_to_write_inside_the_repo(tmp_path, corpus):
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in corpus.rows), encoding="utf-8")
    done = run_script("scripts/prepare_data.py", "--input", str(source), "--output-dir", str(ROOT / "data"))
    assert done.returncode != 0
    assert "inside the repo" in done.stderr
    assert not (ROOT / "data").exists()
