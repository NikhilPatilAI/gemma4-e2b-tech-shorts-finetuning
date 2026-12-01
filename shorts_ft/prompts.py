"""The exact prompt layout used in the training rows."""

from shorts_ft.config import STYLES

SYSTEM_PROMPT = (
    "You are VIRAL-TECH, an expert short-form content writer for technology, AI, "
    "coding, startups, software, and developer culture. Write accurate, engaging "
    "scripts for YouTube Shorts and Instagram Reels. Use a strong opening hook, "
    "clear timed beats, a useful payoff, and a concise call to action. Do not invent "
    "facts that are not supported by the supplied topic."
)

# Both lines were constant in all 5,000 rows, so the adapter never saw another value.
PLATFORMS = "youtube_shorts, instagram_reels"
TARGET_LENGTH = "about 50 seconds"


def build_user_prompt(
    topic: str,
    style: str,
    *,
    platforms: str = PLATFORMS,
    target_length: str = TARGET_LENGTH,
) -> str:
    topic = topic.strip()
    if not topic:
        raise ValueError("topic is empty")
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}, expected one of {STYLES}")
    return (
        "Create a short-form technology video script.\n"
        f"Topic: {topic}\n"
        f"Style: {style}\n"
        f"Platforms: {platforms}\n"
        f"Target length: {target_length}\n"
        "Return the hook, timed script beats, payoff, CTA, and hashtags."
    )


def build_messages(topic: str, style: str, **kwargs: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(topic, style, **kwargs)},
    ]
