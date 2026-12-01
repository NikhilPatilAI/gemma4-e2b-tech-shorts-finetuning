"""Generate one script from chat messages."""

from typing import Any

from shorts_ft.inference.decoding import DecodingConfig


def generate_text(
    model: Any,
    processor: Any,
    messages: list[dict[str, str]],
    decoding: DecodingConfig,
) -> str:
    import torch

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(decoding.seed)
    model.eval()
    with torch.inference_mode():
        output = model.generate(**inputs, **decoding.generate_kwargs())
    new_tokens = output[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()
