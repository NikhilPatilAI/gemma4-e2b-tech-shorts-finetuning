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
_BEAT_PREFIX = re.compile(r"^[\s*_\-(\[#•>]*$")
_TAG = re.compile(r"#\w+")
_STRICT_TAG = re.compile(r"#[A-Za-z0-9_]+")
_TARGET = re.compile(r"Target length:\s*(?:about|around|roughly|exactly)?\s*(\d+)\s*seconds", re.IGNORECASE)


@dataclass(frozen=True)
class TimedBeat:
    start: float
    end: float
    text: str


@dataclass
class LenientScript:
    sections: dict[str, str] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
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
    if not match or not (match["colon"] or not match["rest"]):
        return None
    name = next(key for key in _NAMES if match[key])
    return name, match["rest"]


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
            beats.append(TimedBeat(current.start, current.end, " ".join(p for p in parts if p)))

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
                script.order.append(current)
                parts[current] = []
            parts[current].append(rest)
        elif current is not None:
            parts[current].append(line)
    script.sections = {name: "\n".join(lines).strip() for name, lines in parts.items()}

    beat_lines = script.sections["SCRIPT"].splitlines() if "SCRIPT" in script.sections else text.splitlines()
    script.beats = _collect_beats(beat_lines)
    tag_source = script.sections.get("HASHTAGS", text)
    script.hashtags = _TAG.findall(tag_source)
    hook_lines = [line.strip().strip('"') for line in script.sections.get("HOOK", "").splitlines()]
    script.hook = next((line for line in hook_lines if line), "")
    return script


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
    found = [name for name in SECTIONS if name in script.sections]
    lenient = {
        "sections_present": len(found) == len(SECTIONS),
        "sections_in_order": bool(script.order) and script.order == found,
        "beats_increasing": _increasing(script.beats),
        "duration_in_range": _ends_within(script.beats, target_seconds, 0.20),
        "has_hashtag": bool(tags),
    }
    return FormatResult(strict=strict, lenient=lenient)
