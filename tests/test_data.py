import copy
from pathlib import Path

import pytest

from shorts_ft.data.chat import ChatRowError, load_splits, validate_chat_row
from shorts_ft.data.io import read_jsonl, sha256_file, write_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_chat.jsonl"


@pytest.fixture
def rows():
    return read_jsonl(FIXTURE)


def test_fixture_is_labelled_synthetic(rows):
    assert len(rows) == 10
    assert all("SYNTHETIC" in row["messages"][1]["content"] for row in rows)


def test_write_then_read_round_trips_unicode(tmp_path):
    data = [{"a": "café 😳"}, {"a": "line\nbreak"}]
    path = tmp_path / "nested" / "x.jsonl"
    write_jsonl(path, data)
    assert read_jsonl(path) == data


def test_write_uses_lf_so_hashes_match_on_every_os(tmp_path):
    path = tmp_path / "x.jsonl"
    write_jsonl(path, [{"a": 1}, {"a": 2}])
    assert b"\r\n" not in path.read_bytes()


def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert len(read_jsonl(path)) == 2


@pytest.mark.parametrize("bad", ["{not json}", "[1, 2]", '"text"'])
def test_read_rejects_bad_lines_and_names_the_line(tmp_path, bad):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n' + bad + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"x.jsonl:2"):
        read_jsonl(path)


def test_sha256_matches_known_value(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_valid_rows_pass(rows):
    for row in rows:
        validate_chat_row(row)


def test_wrong_role_order_fails(rows):
    row = copy.deepcopy(rows[0])
    row["messages"].reverse()
    with pytest.raises(ChatRowError, match="roles"):
        validate_chat_row(row)


@pytest.mark.parametrize("value", ["", "   \n", None, 5])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_empty_or_non_text_content_fails(rows, index, value):
    row = copy.deepcopy(rows[0])
    row["messages"][index]["content"] = value
    with pytest.raises(ChatRowError, match="content"):
        validate_chat_row(row)


@pytest.mark.parametrize("row", [{}, {"messages": None}, {"messages": "text"}, {"messages": [1, 2, 3]}])
def test_malformed_row_fails(row):
    with pytest.raises(ChatRowError):
        validate_chat_row(row)


def make_split_dir(tmp_path, rows):
    for name, part in (("train", rows[:6]), ("validation", rows[6:8]), ("test", rows[8:])):
        write_jsonl(tmp_path / f"{name}.jsonl", part)
    return tmp_path


def test_load_splits_returns_all_three(tmp_path, rows):
    splits = load_splits(make_split_dir(tmp_path, rows))
    assert {name: len(part) for name, part in splits.items()} == {"train": 6, "validation": 2, "test": 2}


def test_load_splits_checks_counts(tmp_path, rows):
    folder = make_split_dir(tmp_path, rows)
    with pytest.raises(ValueError, match="train has 6 rows, expected 7"):
        load_splits(folder, expected_rows={"train": 7})


def test_load_splits_checks_hashes(tmp_path, rows):
    folder = make_split_dir(tmp_path, rows)
    load_splits(folder, expected_sha256={"test": sha256_file(folder / "test.jsonl")})
    with pytest.raises(ValueError, match=r"test.jsonl hash"):
        load_splits(folder, expected_sha256={"test": "0" * 64})


def test_load_splits_names_the_bad_row(tmp_path, rows):
    folder = make_split_dir(tmp_path, rows)
    write_jsonl(folder / "test.jsonl", [rows[0], {"messages": []}])
    with pytest.raises(ChatRowError, match=r"test.jsonl row 1"):
        load_splits(folder)
