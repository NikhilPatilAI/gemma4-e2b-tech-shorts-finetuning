"""Encoding and whitespace cleanup."""

import hashlib
import re
from typing import Any

# UTF-8 text that was decoded as Windows-1252. Longer patterns come first. The original script put
# the two character prefix before the dash and ellipsis patterns, so those never matched.
ENCODING_FIXES = (
    ("â€™", "'"),
    ("â€˜", "'"),
    ("â€œ", '"'),
    ("â€“", "-"),
    ("â€”", "-"),
    ("â€¦", "..."),
    ("â€", '"'),
    ("Â", ""),
)


def has_encoding_damage(text: str) -> bool:
    return any(bad in text for bad, _ in ENCODING_FIXES)


def clean_text(value: Any, limit: int = 1800) -> str:
    text = str(value or "")
    for bad, good in ENCODING_FIXES:
        text = text.replace(bad, good)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].strip()


def normalized_hash(text: str) -> str:
    """Hash that ignores case and spacing. Two equal hashes mean an exact duplicate script."""
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
