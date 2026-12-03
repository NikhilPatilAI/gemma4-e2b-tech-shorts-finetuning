import json
from pathlib import Path

import pytest

from shorts_ft.config import PAD_TOKEN_ID, STOP_TOKEN_IDS
from shorts_ft.inference.decoding import EVAL_DECODING, DecodingConfig

ROOT = Path(__file__).resolve().parents[1]


def test_greedy_sets_stop_tokens_and_no_sampling_settings():
    kwargs = DecodingConfig().generate_kwargs()
    assert kwargs == {
        "max_new_tokens": 600,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "eos_token_id": list(STOP_TOKEN_IDS),
        "pad_token_id": PAD_TOKEN_ID,
    }


def test_sampling_settings_are_all_explicit():
    kwargs = DecodingConfig(do_sample=True, temperature=0.7, top_p=0.9).generate_kwargs()
    # top_k must be sent, or the base model's generation config would add top_k=64.
    assert (kwargs["temperature"], kwargs["top_p"], kwargs["top_k"]) == (0.7, 0.9, 0)


@pytest.mark.parametrize(
    "bad",
    [
        {"max_new_tokens": 0},
        {"do_sample": True, "temperature": 0.0},
        {"do_sample": True, "top_p": 1.5},
        {"top_k": -1},
        {"stop_token_ids": ()},
    ],
)
def test_bad_settings_fail(bad):
    with pytest.raises(ValueError):
        DecodingConfig(**bad)


def test_settings_can_be_saved_with_results():
    saved = DecodingConfig(seed=7).as_dict()
    assert saved["seed"] == 7
    assert saved["stop_token_ids"] == list(STOP_TOKEN_IDS)
    json.dumps(saved)


def test_evaluation_settings_are_fixed_before_any_run():
    assert EVAL_DECODING.do_sample is False
    assert EVAL_DECODING.max_new_tokens == 1024
    assert EVAL_DECODING.repetition_penalty == 1.0


def test_stop_tokens_match_the_pinned_generation_config():
    path = ROOT / ".hf_cache" / "gemma-4-E2B-it" / "generation_config.json"
    if not path.exists():
        pytest.skip("pinned model files are not downloaded")
    config = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(config["eos_token_id"]) == STOP_TOKEN_IDS
    assert config["pad_token_id"] == PAD_TOKEN_ID
