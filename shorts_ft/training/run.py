"""Build the trainer used by the Colab notebook."""

from typing import Any

from shorts_ft.training.collator import CompletionOnlyCollator
from shorts_ft.training.settings import sft_kwargs


def build_trainer(
    *,
    model: Any,
    processor: Any,
    dtype: Any,
    splits: dict[str, list[dict[str, Any]]],
    mode: str,
    output_dir: str,
) -> Any:
    """Return an SFTTrainer. The test split is never read here."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    smoke = mode == "smoke"
    args = SFTConfig(**sft_kwargs(mode, output_dir, bf16=dtype == torch.bfloat16))
    train_rows = splits["train"][:64] if smoke else splits["train"]
    eval_dataset = None if smoke else Dataset.from_list(splits["validation"])
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=eval_dataset,
        processing_class=processor,
        data_collator=CompletionOnlyCollator(processor),
    )
