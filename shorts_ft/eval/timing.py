"""Length and speaking time.

Speaking time is estimated at 2.5 words per second (150 words per minute), a common rate for spoken
English. It is an assumption, so the report shows word counts too.
"""

import re
from typing import Any

from shorts_ft.eval.format_check import parse_lenient

WORDS_PER_SECOND = 2.5
_WORD = re.compile(r"[\w']+")
_TAG = re.compile(r"#\w+")


def spoken_words(text: str) -> int:
    script = parse_lenient(text)
    if script.beats:
        return sum(len(_WORD.findall(beat.text)) for beat in script.beats)
    return len(_WORD.findall(_TAG.sub(" ", text)))


def timing_stats(text: str, target_seconds: float) -> dict[str, Any]:
    words = spoken_words(text)
    estimated = words / WORDS_PER_SECOND
    beats = parse_lenient(text).beats
    return {
        "words": words,
        "estimated_seconds": estimated,
        "estimated_error_seconds": estimated - target_seconds,
        "estimated_within_20_percent": abs(estimated - target_seconds) <= 0.2 * target_seconds,
        "stated_seconds": beats[-1].end if beats else None,
    }
