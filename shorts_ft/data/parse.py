"""Strict parser for reference scripts. Generated text is checked elsewhere, with looser rules."""

import re
from dataclasses import dataclass


class ReferenceParseError(ValueError):
    """The text does not have the reference layout."""


@dataclass(frozen=True)
class Beat:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ReferenceScript:
    hook: str
    beats: tuple[Beat, ...]
    payoff: str
    cta: str
    hashtags: tuple[str, ...]

    @property
    def body(self) -> str:
        """Spoken text without the first beat, which only repeats the hook."""
        return " ".join(beat.text for beat in self.beats[1:])


LAYOUT = re.compile(
    r"HOOK: (?P<hook>.+)\n\nSCRIPT:\n(?P<beats>(?:\d+-\d+s: .+\n)+)"
    r"PAYOFF: (?P<payoff>.+)\nCTA: (?P<cta>.+?)(?:\n\nHASHTAGS: (?P<tags>.+))?"
)
BEAT = re.compile(r"(\d+)-(\d+)s: (.+)")


def parse_reference(text: str) -> ReferenceScript:
    match = LAYOUT.fullmatch(text.strip())
    if match is None:
        raise ReferenceParseError("text does not match the reference layout")
    beats = tuple(Beat(int(a), int(b), t) for a, b, t in BEAT.findall(match["beats"]))
    return ReferenceScript(
        hook=match["hook"],
        beats=beats,
        payoff=match["payoff"],
        cta=match["cta"],
        hashtags=tuple((match["tags"] or "").split()),
    )
