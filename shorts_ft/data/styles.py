"""The five style templates.

A style is three fixed strings around the same source text. No model wrote or rewrote anything.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StyleSpec:
    name: str
    hook_prefix: str
    payoff: str
    cta: str


STYLE_SPECS = (
    StyleSpec(
        "proof_first_explainer",
        "This is why builders are paying attention:",
        "Lead with proof, then explain the mechanism.",
        "Save this if you build with tech.",
    ),
    StyleSpec(
        "contrarian_warning",
        "Most people are reading this tech trend wrong:",
        "Call out the mistake, then show the sharper interpretation.",
        "Use this before you copy the obvious take.",
    ),
    StyleSpec(
        "developer_lesson",
        "A developer would notice this immediately:",
        "Turn the source into a practical builder lesson.",
        "Steal the principle, not just the tool.",
    ),
    StyleSpec(
        "founder_story",
        "The founder lesson hiding in this is simple:",
        "Frame the source as a decision, tradeoff, or growth moment.",
        "Send this to a builder who needs the reminder.",
    ),
    StyleSpec(
        "listicle_breakdown",
        "Three things this proves about tech right now:",
        "Compress the source into a tight three-part breakdown.",
        "Save this as a shortcut for your next tech video.",
    ),
)
