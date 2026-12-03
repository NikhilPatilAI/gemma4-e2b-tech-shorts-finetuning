"""Decoding settings, saved with every result so base and adapter runs can be compared.

Every setting is passed explicitly. The base model's generation config samples with top_k=64, and
the 2026-07-13 training run changed the adapter's stop token to <eos> only. Relying on either
default would make base and adapter decode differently.
"""

from dataclasses import asdict, dataclass
from typing import Any

from shorts_ft.config import PAD_TOKEN_ID, SEED, STOP_TOKEN_IDS


@dataclass(frozen=True)
class DecodingConfig:
    max_new_tokens: int = 600
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int = SEED
    stop_token_ids: tuple[int, ...] = STOP_TOKEN_IDS
    pad_token_id: int = PAD_TOKEN_ID

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self.do_sample and self.temperature <= 0:
            raise ValueError("temperature must be above 0 when sampling")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be 0 (off) or more")
        if not self.stop_token_ids:
            raise ValueError("at least one stop token is needed")

    def generate_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
            "eos_token_id": list(self.stop_token_ids),
            "pad_token_id": self.pad_token_id,
        }
        if self.do_sample:
            kwargs |= {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}
        return kwargs

    def as_dict(self) -> dict[str, Any]:
        saved = asdict(self)
        saved["stop_token_ids"] = list(self.stop_token_ids)
        return saved


# Fixed before any evaluation run. Greedy, so both models get one deterministic answer per prompt.
# 1,024 new tokens. The first choice, 640, cut off the base model on 10 of 10 validation smoke prompts
# (it writes long production notes), which mixed the cap into its format score. Changed on validation.
EVAL_DECODING = DecodingConfig(max_new_tokens=1024)
