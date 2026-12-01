"""Turn collected source records into templated scripts.

Ported from the original builder. Two things changed. IDs come from a hash of the source and style,
because the old ones used Python's hash(), which differs in every process. The encoding fixes run in
the right order. Neither changes the script text of the trained rows.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from shorts_ft.data.normalize import clean_text
from shorts_ft.data.styles import STYLE_SPECS, StyleSpec

TECH_TAGS = ("ai", "coding", "developer", "startup", "tech", "software", "buildinpublic")
ALWAYS_TAGS = ("developer", "tech")
COMMON_WORDS = {"the", "and", "to", "of", "is", "in", "for", "this", "that", "with", "you", "it"}
BEAT_LABELS = ("3-10s", "10-20s", "20-35s", "35-50s")
VISUAL_DIRECTION = "talking head + screen recording + kinetic text overlays"
MIN_SCRIPT_CHARS = 220

Row = dict[str, Any]


@dataclass(frozen=True)
class Corpus:
    rows: list[Row]
    counts: dict[str, int]


def is_englishish(text: str) -> bool:
    if not text or len(text) < 40:
        return False
    ascii_share = sum(1 for ch in text if ord(ch) < 128 or ch.isspace()) / len(text)
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 8:
        return False
    common = sum(1 for word in words[:160] if word in COMMON_WORDS)
    return ascii_share >= 0.88 and common >= 2


def source_text(record: Row) -> str:
    title = clean_text(record.get("title"), 240)
    body = clean_text(record.get("body"), 1800)
    return f"{title}. {body}".strip() if body else title


def chunk_sentences(text: str, count: int = 4) -> list[str]:
    """First `count` sentences, or word windows when there are too few sentences.

    Captions often have no punctuation, so most rows use the word windows. A window can end in the
    middle of a sentence.
    """
    parts = [clean_text(part, 260) for part in re.split(r"(?<=[.!?])\s+", text)]
    sentences = [part for part in parts if len(part) > 25]
    if len(sentences) >= count:
        return sentences[:count]
    words = text.split()
    if not words:
        return []
    step = max(18, min(34, len(words) // max(count, 1)))
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + step]).strip()
        if len(chunk) > 25:
            chunks.append(chunk)
        if len(chunks) >= count:
            break
    return chunks


def hashtags(record: Row) -> list[str]:
    """Substring match on seven words, so "ai" also matches inside words such as "said"."""
    text = f"{record.get('title', '')} {record.get('body', '')}".lower()
    tags = [
        f"#{tag}"
        for tag in TECH_TAGS
        if tag in ALWAYS_TAGS or ("build" if tag == "buildinpublic" else tag) in text
    ]
    return list(dict.fromkeys(tags))[:5]


def row_id(source_key: str, style_name: str) -> str:
    return hashlib.sha256(f"{source_key}\n{style_name}".encode()).hexdigest()[:16]


def build_script(record: Row, style: StyleSpec) -> Row | None:
    """Return one templated row, or None when the source text is unusable."""
    text = source_text(record)
    if not is_englishish(text):
        return None
    title = clean_text(record.get("title"), 180) or "Tech insight"
    beats = chunk_sentences(text, len(BEAT_LABELS))
    if len(beats) < 2:
        return None

    hook = f"{style.hook_prefix} {title}"
    lines = [f"HOOK: {hook}", "", "SCRIPT:", f"0-3s: {hook}"]
    lines += [f"{label}: {beat}" for label, beat in zip(BEAT_LABELS, beats, strict=False)]
    lines += [f"PAYOFF: {style.payoff}", f"CTA: {style.cta}"]
    script = "\n".join(lines)
    if len(script) < MIN_SCRIPT_CHARS:
        return None

    platform = str(record.get("platform") or "unknown")
    url = str(record.get("url") or "")
    return {
        "id": row_id(url or f"{platform}:{title}", style.name),
        "target_platforms": ["youtube_shorts", "instagram_reels"],
        "script_type": style.name,
        "source": {
            "platform": platform,
            "url": url,
            "creator": record.get("creator", ""),
            "engagement": int(record.get("engagement") or 0),
            "source_kind": record.get("source", ""),
        },
        "title": title,
        "hook": hook,
        "script": script,
        "hashtags": hashtags(record),
        "visual_direction": VISUAL_DIRECTION,
    }


def build_corpus(records: list[Row], target: int) -> Corpus:
    """Build every style for every usable source, then select `target` rows.

    Selection takes one style at a time over all sources, most viewed first. The last style to fit is
    therefore filled from the most viewed sources only.
    """
    counts: Counter[str] = Counter(records_loaded=len(records))
    seen: set[tuple[str, str, str]] = set()
    by_source: dict[str, dict[str, Row]] = {}
    engagement: dict[str, int] = {}

    for record in records:
        built = [row for style in STYLE_SPECS if (row := build_script(record, style))]
        if not built:
            counts["rejected_not_english_or_too_short"] += 1
        for row in built:
            signature = (row["source"]["url"], row["script_type"], row["hook"][:120])
            if signature in seen:
                counts["duplicate_variants_dropped"] += 1
                continue
            seen.add(signature)
            key = row["source"]["url"] or f"{row['source']['platform']}::{row['title']}"
            by_source.setdefault(key, {})[row["script_type"]] = row
            engagement[key] = max(engagement.get(key, 0), row["source"]["engagement"])

    counts["sources_eligible"] = len(by_source)
    counts["variants_built"] = sum(len(variants) for variants in by_source.values())
    if counts["variants_built"] < target:
        raise ValueError(f"only {counts['variants_built']} rows can be built, {target} were requested")

    order = sorted(by_source, key=lambda key: (engagement[key], key), reverse=True)
    candidates = (
        by_source[key][style.name] for style in STYLE_SPECS for key in order if style.name in by_source[key]
    )
    rows = [row for row, _ in zip(candidates, range(target), strict=False)]
    counts["rows_selected"] = len(rows)
    return Corpus(rows=rows, counts=dict(counts))
