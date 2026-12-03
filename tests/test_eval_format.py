import pytest

from shorts_ft.eval.format_check import check_format, parse_lenient, requested_seconds

GOOD = (
    "HOOK: Prefix: Invented topic\n\nSCRIPT:\n0-3s: Prefix: Invented topic\n3-10s: One.\n"
    "10-20s: Two.\n20-35s: Three.\n35-50s: Four.\nPAYOFF: Pay.\nCTA: Act.\n\nHASHTAGS: #developer #tech"
)
MARKDOWN = (
    "Sure! Here is your script.\n\n**Hook:** A made up opening\n\n## Script\n"
    "**(0-4 seconds)** Opening words.\n[0:04-0:20] Middle words.\n(20s - 48s) Closing words.\n\n"
    "**Payoff:** The point.\n**Call to action:** Follow.\n\n**Hashtags:** #ai #tech"
)


def test_requested_seconds_reads_the_prompt():
    assert requested_seconds("x\nTarget length: about 50 seconds\ny") == 50
    assert requested_seconds("Target length: exactly 30 seconds") == 30
    assert requested_seconds("no target") is None


def test_reference_layout_passes_strict_and_lenient():
    result = check_format(GOOD, 50)
    assert result.strict_pass and result.lenient_pass
    assert all(result.strict.values()) and all(result.lenient.values())


def test_markdown_layout_fails_strict_but_passes_lenient():
    result = check_format(MARKDOWN, 50)
    assert not result.strict_pass
    assert result.lenient_pass, result.lenient


def test_lenient_parser_reads_markdown_headings_and_time_formats():
    script = parse_lenient(MARKDOWN)
    assert script.order == ["HOOK", "SCRIPT", "PAYOFF", "CTA", "HASHTAGS"]
    assert [(b.start, b.end) for b in script.beats] == [(0, 4), (4, 20), (20, 48)]
    assert script.beats[0].text == "Opening words."
    assert script.hashtags == ["#ai", "#tech"]
    assert script.hook == "A made up opening"


def test_a_line_that_only_starts_with_a_section_word_is_not_a_heading():
    script = parse_lenient("Hook them early with a story.\nScript writers know this.")
    assert script.order == []


def test_years_are_not_read_as_beats():
    assert parse_lenient("SCRIPT:\nFrom 2023-2024 the tool grew.").beats == []


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        (lambda t: t.replace("CTA: Act.\n", ""), "layout"),
        (lambda t: "Here you go:\n" + t, "layout"),
        (lambda t: t.replace("10-20s", "11-20s"), "beats_contiguous_from_zero"),
        (lambda t: t.replace("35-50s", "35-70s"), "duration_in_range"),
        (lambda t: t.replace("#developer #tech", "#developer"), "hashtags_valid"),
        (lambda t: t.replace("#developer #tech", "#tech #tech"), "hashtags_valid"),
        (lambda t: t.replace("#developer #tech", "developer tech"), "hashtags_valid"),
    ],
)
def test_each_strict_rule_can_fail_on_its_own(change, rule):
    result = check_format(change(GOOD), 50)
    assert not result.strict[rule]
    assert [name for name, ok in result.strict.items() if not ok] == [rule]


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        (lambda t: t.replace("PAYOFF: Pay.\n", ""), "sections_present"),
        (lambda t: t.replace("PAYOFF: Pay.\nCTA: Act.", "CTA: Act.\nPAYOFF: Pay."), "sections_in_order"),
        (lambda t: t.replace("10-20s", "2-20s"), "beats_increasing"),
        (lambda t: t.replace("35-50s", "35-80s"), "duration_in_range"),
        (lambda t: t.replace("#developer #tech", "none"), "has_hashtag"),
    ],
)
def test_each_lenient_rule_can_fail_on_its_own(change, rule):
    result = check_format(change(GOOD), 50)
    assert [name for name, ok in result.lenient.items() if not ok] == [rule]


def test_reference_that_ends_early_fails_only_the_duration_rule():
    short = GOOD.replace("20-35s: Three.\n35-50s: Four.\n", "")
    result = check_format(short, 50)
    assert [name for name, ok in result.strict.items() if not ok] == ["duration_in_range"]


def test_empty_output_fails_everything():
    result = check_format("", 50)
    assert not any(result.strict.values()) and not any(result.lenient.values())


def test_strict_duration_allows_10_percent_and_lenient_20():
    result = check_format(GOOD.replace("35-50s", "35-58s"), 50)
    assert not result.strict["duration_in_range"]
    assert result.lenient["duration_in_range"]
    assert check_format(GOOD.replace("35-50s", "35-55s"), 50).strict["duration_in_range"]


def test_strict_beats_must_start_at_zero():
    shifted = GOOD.replace("0-3s: Prefix", "1-3s: Prefix")
    assert [name for name, ok in check_format(shifted, 50).strict.items() if not ok] == [
        "beats_contiguous_from_zero"
    ]


def test_strict_hashtags_allow_at_most_five():
    six = GOOD.replace("#developer #tech", "#a #b #c #d #e #f")
    five = GOOD.replace("#developer #tech", "#a #b #c #d #e")
    assert not check_format(six, 50).strict["hashtags_valid"]
    assert check_format(five, 50).strict["hashtags_valid"]


PRODUCTION = (
    "Here is the script:\n\n### Script\n\n**[0:00 - 0:03] HOOK (High energy)**\n\n"
    "**(Visual: a quick shot of a pretend gadget.)**\n\n"
    "**VOICEOVER (Fast):** Stop buying the pretend gadget today.\n\n"
    "**[0:03 - 0:10] THE SETUP**\n\n[On-screen text: invented numbers]\n\n"
    "**VOICEOVER:** Here is what the invented test showed us.\n\n"
    "### Timing Breakdown\n\n| Time | Action |\n|---|---|\n| 0:00 | Hook |\n"
)


def test_beat_text_includes_spoken_lines_below_the_timestamp():
    beats = parse_lenient(PRODUCTION).beats
    assert [(b.start, b.end) for b in beats] == [(0, 3), (3, 10)]
    assert beats[0].text == "HOOK (High energy) Stop buying the pretend gadget today."
    assert beats[1].text == "THE SETUP Here is what the invented test showed us."


def test_reference_beats_are_unchanged_by_continuation_lines():
    beats = parse_lenient(GOOD).beats
    assert [b.text for b in beats] == ["Prefix: Invented topic", "One.", "Two.", "Three.", "Four."]
