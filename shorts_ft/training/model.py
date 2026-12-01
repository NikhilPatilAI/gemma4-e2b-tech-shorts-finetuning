"""Model loading for QLoRA. Heavy imports stay inside functions so CPU tests do not need torch."""

from typing import Any

from shorts_ft.config import MODEL_ID, MODEL_REVISION
from shorts_ft.training.settings import LORA_TARGETS, lora_kwargs

MULTIMODAL_PARTS = ("vision_tower", "audio_tower", "embed_vision", "embed_audio")

# The original run skipped prepare_model_for_kbit_training because a T4 has less than 16 GB.
KBIT_PREP_MIN_GPU_GB = 16.0


def strip_multimodal_towers(model: Any) -> None:
    """Drop the unused vision and audio parts so LoRA can only attach to the text model."""
    for part in MULTIMODAL_PARTS:
        setattr(model.model, part, None)
    left = [
        name for name, module in model.named_modules() if type(module).__name__ == "Gemma4ClippableLinear"
    ]
    if left:
        raise RuntimeError(f"Gemma4ClippableLinear wrappers remain: {left[:10]}")


def verify_lora_targets(model: Any) -> int:
    """Return the number of LoRA targets. Fail unless all are 4 bit text projections."""
    targets = [
        (name, type(module).__name__)
        for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] in LORA_TARGETS
    ]
    if not targets:
        raise RuntimeError("no LoRA projection modules were found")
    wrong = [
        (name, kind) for name, kind in targets if kind != "Linear4bit" or ".language_model." not in name
    ]
    if wrong:
        raise RuntimeError(f"unexpected LoRA targets: {wrong[:10]}")
    return len(targets)


def compute_dtype() -> Any:
    """Same choice as the original run.

    On a T4 this returns bfloat16, because torch counts emulated support. The T4 has no native
    bfloat16, so the original run used the emulated path.
    """
    import torch

    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_base_4bit(
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    token: str | None = None,
) -> tuple[Any, Any, Any]:
    """Return (model, processor, dtype) for the text-only 4 bit base model."""
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    dtype = compute_dtype()
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_storage=dtype,
    )
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        token=token,
        quantization_config=quantization,
        dtype=dtype,
        device_map="auto",
    )
    strip_multimodal_towers(model)
    return model, processor, dtype


def prepare_for_training(model: Any) -> Any:
    """Attach the LoRA adapter before the trainer sees the model."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model.config.use_cache = False
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if gpu_gb > KBIT_PREP_MIN_GPU_GB:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    verify_lora_targets(model)
    return get_peft_model(model, LoraConfig(**lora_kwargs()))
