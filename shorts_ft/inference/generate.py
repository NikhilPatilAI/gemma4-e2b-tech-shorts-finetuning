"""Generate scripts from chat messages."""

from typing import Any

from shorts_ft.inference.decoding import DecodingConfig


def render_prompt(processor: Any, messages: list[dict[str, str]]) -> str:
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def generate_batch(
    model: Any,
    processor: Any,
    batch: list[list[dict[str, str]]],
    decoding: DecodingConfig,
) -> list[dict[str, Any]]:
    """Generate one answer per conversation. Left padding keeps every prompt next to its answer.

    A fresh GenerationConfig is built from `decoding`, so nothing comes from the model's own config.
    """
    import torch
    from transformers import GenerationConfig

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    tokenizer.padding_side = "left"
    prompts = [render_prompt(processor, messages) for messages in batch]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(decoding.seed)
    model.eval()
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=GenerationConfig(**decoding.generate_kwargs()))
    prompt_length = inputs["input_ids"].shape[-1]
    stops = set(decoding.stop_token_ids)
    results = []
    for row in output:
        new = [token for token in row[prompt_length:].tolist() if token != decoding.pad_token_id]
        results.append(
            {
                "text": tokenizer.decode(new, skip_special_tokens=True).strip(),
                "new_tokens": len(new),
                "stopped": bool(new) and new[-1] in stops,
            }
        )
    return results


def generate_text(
    model: Any,
    processor: Any,
    messages: list[dict[str, str]],
    decoding: DecodingConfig,
) -> str:
    return generate_batch(model, processor, [messages], decoding)[0]["text"]
