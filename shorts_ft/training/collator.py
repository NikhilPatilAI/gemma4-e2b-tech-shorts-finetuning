"""Batch collator with completion-only labels."""

from typing import Any

from shorts_ft.config import ASSISTANT_HEADER, MAX_LENGTH
from shorts_ft.training.masking import mask_prompt


class CompletionOnlyCollator:
    def __init__(self, processor: Any, max_length: int = MAX_LENGTH) -> None:
        self.processor = processor
        self.max_length = max_length
        self.header_ids = processor.tokenizer.encode(ASSISTANT_HEADER, add_special_tokens=False)
        if not self.header_ids:
            raise ValueError("the tokenizer returned no tokens for the assistant header")

    def __call__(self, examples: list[dict[str, Any]]) -> Any:
        texts = [
            self.processor.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            ).strip()
            for example in examples
        ]
        batch = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=8,
        )
        ids = batch["input_ids"].tolist()
        masks = batch["attention_mask"].tolist()
        labels = [
            mask_prompt(row, mask, self.header_ids) for row, mask in zip(ids, masks, strict=True)
        ]
        batch["labels"] = batch["input_ids"].new_tensor(labels)
        return batch
