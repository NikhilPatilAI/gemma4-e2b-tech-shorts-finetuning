"""Deterministic format checks for generated scripts.

Strict means the exact trained layout. Lenient means any reasonable reading of the prompt: the five
sections in order with any heading style, timed beats in any common time format, and at least one
hashtag. Both are fixed before any model output is scored. EVALUATION.md lists the rules.
"""

import itertools
import re
from dataclasses import dataclass, field

from shorts_ft.data.parse import ReferenceParseError, parse_reference

SECTIONS = ("HOOK", "SCRIPT", "PAYOFF", "CTA", "HASHTAGS")
_NAMES = {
    "HOOK": r"hook",
    "SCRIPT": r"script|timed\s+beats|beats",
    "PAYOFF": r"pay-?off|takeaway",
    "CTA": r"cta|call[\s-]to[\s-]action",
    "HASHTAGS": r"hashtags?",
}
_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?[*_]*\s*(?P<name>"
    + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _NAMES.items())
    + r")\b\s*[*_]*\s*(?P<colon>:)?\s*[*_]*\s*(?P<rest>.*?)\s*$",
    re.IGNORECASE,
)
_UNIT = r"(?:s|sec|secs|seconds)"
_DASH = r"(?:-|–|—|to)"
_SECONDS = re.compile(
    rf"(?<![\d.:])(?P<a>\d{{1,3}}(?:\.\d+)?)\s*{_UNIT}?\s*{_DASH}\s*(?P<b>\d{{1,3}}(?:\.\d+)?)\s*{_UNIT}\b"
)
_CLOCK = re.compile(rf"(?P<m1>\d{{1,2}}):(?P<s1>\d{{2}})\s*{_DASH}\s*(?P<m2>\d{{1,2}}):(?P<s2>\d{{2}})")
# A markdown heading may open with emoji or other symbols and one framing word ("The Script",
# "Suggested Hashtags"). Any words may follow the section name, because a markdown heading is a heading.
_MARKDOWN_HEADING = re.compile(
    r"^\s*#{1,6}\s+[^\w]*?(?:(?:the|your|suggested|final)\s+)?[*_]*(?P<name>"
    + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _NAMES.items())
    + r")\b[\s*_:]*(?P<rest>.*?)\s*$",
    re.IGNORECASE,
)
# A timed beat labelled with a section, such as "[0:35 - 0:45] THE PAYOFF (The takeaway)". Upper case
# only, so a spoken sentence that starts with "Hook them" is not read as a label.
_LABEL = re.compile(r"^(?:THE\s+)?(?P<name>HOOK|PAY-?OFF|CTA|CALL TO ACTION)\b\s*(?:\([^)]*\))?\s*[:–—-]?\s*")
_LABEL_SECTION = {
    "HOOK": "HOOK",
    "PAYOFF": "PAYOFF",
    "PAY-OFF": "PAYOFF",
    "CTA": "CTA",
    "CALL TO ACTION": "CTA",
}
_BEAT_PREFIX = re.compile(r"^[\s*_\-(\[#•>]*$")
_TAG = re.compile(r"#\w+")
_STRICT_TAG = re.compile(r"#[A-Za-z0-9_]+")
_TARGET = re.compile(r"Target length:\s*(?:about|around|roughly|exactly)?\s*(\d+)\s*seconds", re.IGNORECASE)


@dataclass(frozen=True)
class TimedBeat:
    start: float
    end: float
    text: str
    label: str = ""  # the section this beat is labelled with, if any


@dataclass
class LenientScript:
    sections: dict[str, str] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)  # first appearance, as a heading or a beat label
    labelled: set[str] = field(default_factory=set)  # sections found only as beat labels
    beats: list[TimedBeat] = field(default_factory=list)
    hashtags: list[str] = field(default_factory=list)
    hook: str = ""


@dataclass(frozen=True)
class FormatResult:
    strict: dict[str, bool]
    lenient: dict[str, bool]

    @property
    def strict_pass(self) -> bool:
        return all(self.strict.values())

    @property
    def lenient_pass(self) -> bool:
        return all(self.lenient.values())


def requested_seconds(prompt: str) -> int | None:
    match = _TARGET.search(prompt)
    return int(match[1]) if match else None


def _heading(line: str) -> tuple[str, str] | None:
    match = _HEADING.match(line)
    if match and (match["colon"] or not match["rest"]):
        return next(key for key in _NAMES if match[key]), match["rest"]
    match = _MARKDOWN_HEADING.match(line)
    if match:
        return next(key for key in _NAMES if match[key]), match["rest"].rstrip(" *_")
    return None


def _beat(line: str) -> TimedBeat | None:
    for pattern in (_SECONDS, _CLOCK):
        match = pattern.search(line)
        if match and _BEAT_PREFIX.match(line[: match.start()]):
            if pattern is _SECONDS:
                start, end = float(match["a"]), float(match["b"])
            else:
                start = int(match["m1"]) * 60 + int(match["s1"])
                end = int(match["m2"]) * 60 + int(match["s2"])
            text = line[match.end() :].lstrip(" )]*_:–—-").rstrip(" *_")
            label = _LABEL.match(text)
            if label:
                return TimedBeat(start, end, text[label.end() :], _LABEL_SECTION[label["name"]])
            return TimedBeat(start, end, text)
    return None


_SPEAKER = re.compile(r"^[A-Z][A-Z /]+(?:\s*\([^)]*\))?\s*:\s*")


def _spoken(line: str) -> str:
    """Spoken words of a line under a timestamp. Stage directions, tables, and rules count as none."""
    text = line.replace("*", "").replace("_", " ").strip()
    if not text or text.startswith(("(", "[", "|", "---")):
        return ""
    return _SPEAKER.sub("", text).strip()


def _collect_beats(lines: list[str]) -> list[TimedBeat]:
    """A beat is its timestamp line plus the spoken lines below it, up to the next beat or heading."""
    beats: list[TimedBeat] = []
    parts: list[str] = []
    current: TimedBeat | None = None

    def close() -> None:
        if current is not None:
            text = " ".join(p for p in parts if p)
            beats.append(TimedBeat(current.start, current.end, text, current.label))

    for line in lines:
        beat = _beat(line)
        if beat is not None:
            close()
            current, parts = beat, [beat.text]
        elif current is not None:
            if line.lstrip().startswith("#") or _heading(line):
                close()
                current, parts = None, []
            else:
                parts.append(_spoken(line))
    close()
    return beats


def parse_lenient(text: str) -> LenientScript:
    script = LenientScript()
    current: str | None = None
    parts: dict[str, list[str]] = {}
    for line in text.splitlines():
        found = _heading(line)
        if found:
            current, rest = found
            if current not in parts:
                parts[current] = []
                if current not in script.order:
                    script.order.append(current)
            parts[current].append(rest)
            continue
        beat = _beat(line)
        if beat is not None and beat.label and beat.label not in script.order:
            script.order.append(beat.label)
        if current is not None:
            parts[current].append(line)
    script.sections = {name: "\n".join(lines).strip() for name, lines in parts.items()}
    script.labelled = {name for name in script.order if name not in script.sections}

    beat_lines = script.sections["SCRIPT"].splitlines() if "SCRIPT" in script.sections else text.splitlines()
    script.beats = _collect_beats(beat_lines)
    tag_source = script.sections.get("HASHTAGS", text)
    script.hashtags = _TAG.findall(tag_source)
    hook_lines = [line.strip().strip('"') for line in script.sections.get("HOOK", "").splitlines()]
    script.hook = next((line for line in hook_lines if line), "")
    if not script.hook and "HOOK" in script.labelled:
        script.hook = next((beat.text for beat in script.beats if beat.label == "HOOK"), "")
    return script


def _in_order(script: LenientScript) -> bool:
    """Sections in the trained order by first appearance. A hook given as the label of the first timed
    beat sits inside the script, so it may come after the SCRIPT heading."""
    rank = {name: i for i, name in enumerate(SECTIONS)}
    if "HOOK" in script.labelled:
        rank["HOOK"] = rank["SCRIPT"]
    ranks = [rank[name] for name in script.order]
    return bool(ranks) and all(a <= b for a, b in itertools.pairwise(ranks))


def _increasing(beats: list[TimedBeat]) -> bool:
    starts = [beat.start for beat in beats]
    return (
        len(beats) >= 2
        and all(b.end > b.start for b in beats)
        and all(a < b for a, b in itertools.pairwise(starts))
    )


def _contiguous(beats: list[TimedBeat]) -> bool:
    return (
        len(beats) >= 3
        and beats[0].start == 0
        and all(b.end > b.start for b in beats)
        and all(prev.end == nxt.start for prev, nxt in itertools.pairwise(beats))
    )


def _ends_within(beats: list[TimedBeat], target: float, tolerance: float) -> bool:
    return bool(beats) and target * (1 - tolerance) <= beats[-1].end <= target * (1 + tolerance)


def check_format(text: str, target_seconds: float) -> FormatResult:
    script = parse_lenient(text)
    try:
        parse_reference(text)
        layout = True
    except ReferenceParseError:
        layout = False
    tags = script.hashtags
    strict = {
        "layout": layout,
        "beats_contiguous_from_zero": _contiguous(script.beats),
        "duration_in_range": _ends_within(script.beats, target_seconds, 0.10),
        "hashtags_valid": 2 <= len(tags) <= 5
        and len(set(tags)) == len(tags)
        and all(_STRICT_TAG.fullmatch(tag) for tag in tags),
    }
    lenient = {
        "sections_present": set(script.order) == set(SECTIONS),
        "sections_in_order": _in_order(script),
        "beats_increasing": _increasing(script.beats),
        "duration_in_range": _ends_within(script.beats, target_seconds, 0.20),
        "has_hashtag": bool(tags),
    }
    return FormatResult(strict=strict, lenient=lenient)
