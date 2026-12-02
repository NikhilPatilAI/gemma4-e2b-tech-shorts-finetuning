"""What each compared system is asked, fixed before any run.

base           the base model with the exact training prompt
adapter        the base model plus the LoRA adapter, same prompt
base_prompted  the base model with the training prompt plus a written description of the format
template       a few lines of Python that fill the template with no model at all
reference      the reference answer from the dataset
"""

from typing import Any

from shorts_ft.data.styles import STYLE_SPECS
from shorts_ft.eval.items import EvalItem

# Value: whether the LoRA adapter is switched on.
MODEL_ARMS = {"base": False, "adapter": True, "base_prompted": False}
ARMS = (*MODEL_ARMS, "template", "reference")
_SPECS = {spec.name: spec for spec in STYLE_SPECS}

# A practitioner's format prompt. It gives the layout and a one line meaning per style. It does not
# give the exact hook prefixes or calls to action, which only someone with the dataset would know.
FORMAT_GUIDE = (
    "Write the answer in exactly this layout and nothing else:\n\n"
    "HOOK: <one opening line>\n\n"
    "SCRIPT:\n"
    "0-3s: <the hook, spoken>\n"
    "3-10s: <beat>\n"
    "10-20s: <beat>\n"
    "20-35s: <beat>\n"
    "35-50s: <beat>\n"
    "PAYOFF: <the main takeaway>\n"
    "CTA: <one call to action>\n\n"
    "HASHTAGS: <2 to 5 hashtags>\n\n"
    "Style meanings:\n" + "\n".join(f"- {spec.name}: {spec.payoff}" for spec in STYLE_SPECS)
)


def arm_messages(item: EvalItem, arm: str) -> list[dict[str, str]]:
    if arm in ("base", "adapter"):
        prompt = item.prompt
    elif arm == "base_prompted":
        prompt = f"{item.prompt}\n\n{FORMAT_GUIDE}"
    else:
        raise ValueError(f"{arm} is not a model arm")
    return [{"role": "system", "content": item.system}, {"role": "user", "content": prompt}]


def template_script(item: EvalItem) -> str:
    """The style template with generic filler. It shows what format and style scores a model gets
    for free by copying the template, with no content at all."""
    spec = _SPECS[item.style]
    hook = f"{spec.hook_prefix} {item.topic}"
    return (
        f"HOOK: {hook}\n\nSCRIPT:\n0-3s: {hook}\n3-10s: {item.topic}.\n"
        "10-20s: Here is what changed and why it matters.\n"
        "20-35s: Here is how it works in practice.\n"
        "35-50s: Here is what to do next.\n"
        f"PAYOFF: {spec.payoff}\nCTA: {spec.cta}\n\nHASHTAGS: #developer #tech"
    )


def fixed_text(item: EvalItem, arm: str) -> dict[str, Any]:
    """Output of an arm that needs no model."""
    if arm == "template":
        return {"text": template_script(item), "new_tokens": None, "stopped": True}
    if arm == "reference":
        return {"text": item.reference, "new_tokens": None, "stopped": True}
    raise ValueError(f"{arm} needs a model")
