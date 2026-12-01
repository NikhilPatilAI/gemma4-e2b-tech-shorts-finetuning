"""Training settings, kept identical to the original 2026-07-13 notebook run."""

from typing import Any

from shorts_ft.config import MAX_LENGTH, SEED

MODES = ("smoke", "full")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_kwargs() -> dict[str, Any]:
    return {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(LORA_TARGETS),
    }


def sft_kwargs(mode: str, output_dir: str, *, bf16: bool) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    smoke = mode == "smoke"
    return {
        "output_dir": output_dir,
        "max_length": MAX_LENGTH,
        "num_train_epochs": 1,
        "max_steps": 10 if smoke else -1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4 if smoke else 16,
        "learning_rate": 1e-4,
        "warmup_steps": 1 if smoke else 15,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "fp16": not bf16,
        "bf16": bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1 if smoke else 10,
        "eval_strategy": "no" if smoke else "steps",
        "eval_steps": 100,
        "save_strategy": "steps",
        "save_steps": 10 if smoke else 50,
        "save_total_limit": 2,
        "report_to": "tensorboard",
        "seed": SEED,
        "packing": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "remove_unused_columns": False,
    }
