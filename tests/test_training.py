from types import SimpleNamespace

import pytest

from shorts_ft import config
from shorts_ft.training.collator import CompletionOnlyCollator
from shorts_ft.training.masking import IGNORE_INDEX, HeaderNotFoundError, find_subsequence, mask_prompt
from shorts_ft.training.model import strip_multimodal_towers, verify_lora_targets
from shorts_ft.training.settings import lora_kwargs, sft_kwargs


@pytest.mark.parametrize(
    ("sequence", "pattern", "expected"),
    [
        ([1, 2, 3, 4], [3, 4], 2),
        ([1, 2, 3], [1], 0),
        ([1, 2, 1, 2], [1, 2], 0),
        ([1, 2, 3], [4], None),
        ([1], [1, 2], None),
        ([], [1], None),
    ],
)
def test_find_subsequence(sequence, pattern, expected):
    assert find_subsequence(sequence, pattern) == expected


def test_find_subsequence_rejects_empty_pattern():
    with pytest.raises(ValueError):
        find_subsequence([1], [])


def test_mask_hides_prompt_and_header_only():
    ids = [2, 10, 11, 90, 91, 20, 21, 99]
    labels = mask_prompt(ids, [1] * 8, [90, 91])
    assert labels == [IGNORE_INDEX] * 5 + [20, 21, 99]


def test_mask_hides_padding_on_either_side():
    header = [90, 91]
    right = mask_prompt([10, 90, 91, 20, 99, 0, 0], [1, 1, 1, 1, 1, 0, 0], header)
    left = mask_prompt([0, 0, 10, 90, 91, 20, 99], [0, 0, 1, 1, 1, 1, 1], header)
    assert right == [IGNORE_INDEX] * 3 + [20, 99] + [IGNORE_INDEX] * 2
    assert left == [IGNORE_INDEX] * 5 + [20, 99]


def test_mask_fails_when_truncation_removed_the_header():
    with pytest.raises(HeaderNotFoundError):
        mask_prompt([10, 11, 12], [1, 1, 1], [90, 91])


def test_mask_fails_when_no_answer_token_is_left():
    with pytest.raises(HeaderNotFoundError, match="no answer"):
        mask_prompt([10, 90, 91, 0], [1, 1, 1, 0], [90, 91])


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return [list(row) for row in self.rows]

    def new_tensor(self, rows):
        return FakeTensor(rows)


class FakeTokenizer:
    def encode(self, text, add_special_tokens):
        assert text == config.ASSISTANT_HEADER
        assert add_special_tokens is False
        return [90, 91]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.template_kwargs = None
        self.call_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "  rendered\n"

    def __call__(self, **kwargs):
        self.call_kwargs = kwargs
        count = len(kwargs["text"])
        return {
            "input_ids": FakeTensor([[10, 90, 91, 20, 99, 0]] * count),
            "attention_mask": FakeTensor([[1, 1, 1, 1, 1, 0]] * count),
        }


def test_collator_masks_and_uses_the_training_settings():
    processor = FakeProcessor()
    batch = CompletionOnlyCollator(processor)([{"messages": []}, {"messages": []}])
    assert batch["labels"].tolist() == [[IGNORE_INDEX] * 3 + [20, 99, IGNORE_INDEX]] * 2
    assert processor.call_kwargs["text"] == ["rendered", "rendered"]
    assert processor.call_kwargs["max_length"] == 1024
    assert processor.call_kwargs["truncation"] is True
    assert processor.call_kwargs["pad_to_multiple_of"] == 8
    assert processor.template_kwargs == {
        "tokenize": False,
        "add_generation_prompt": False,
        "enable_thinking": False,
    }


def test_full_run_settings_match_the_original_notebook():
    kwargs = sft_kwargs("full", "out", bf16=True)
    expected = {
        "max_length": 1024,
        "num_train_epochs": 1,
        "max_steps": -1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "learning_rate": 1e-4,
        "warmup_steps": 15,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "logging_steps": 10,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_steps": 50,
        "seed": 42,
        "packing": False,
        "bf16": True,
        "fp16": False,
    }
    assert {key: kwargs[key] for key in expected} == expected


def test_smoke_run_settings_match_the_original_notebook():
    kwargs = sft_kwargs("smoke", "out", bf16=False)
    expected = {
        "max_steps": 10,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 1,
        "logging_steps": 1,
        "eval_strategy": "no",
        "save_steps": 10,
        "bf16": False,
        "fp16": True,
    }
    assert {key: kwargs[key] for key in expected} == expected


def test_unknown_mode_fails():
    with pytest.raises(ValueError, match="mode"):
        sft_kwargs("fast", "out", bf16=True)


def test_lora_settings_match_the_original_notebook():
    kwargs = lora_kwargs()
    assert (kwargs["r"], kwargs["lora_alpha"], kwargs["lora_dropout"]) == (16, 32, 0.05)
    assert kwargs["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def make_inner():
    return SimpleNamespace(
        vision_tower=1, audio_tower=1, embed_vision=1, embed_audio=1, language_model="keep"
    )


def test_strip_removes_the_four_multimodal_parts():
    inner = make_inner()
    strip_multimodal_towers(SimpleNamespace(model=inner, named_modules=lambda: []))
    assert (inner.vision_tower, inner.audio_tower, inner.embed_vision, inner.embed_audio) == (None,) * 4
    assert inner.language_model == "keep"


def test_strip_fails_if_a_clippable_wrapper_survives():
    wrapper = type("Gemma4ClippableLinear", (), {})()
    model = SimpleNamespace(model=make_inner(), named_modules=lambda: [("x", wrapper)])
    with pytest.raises(RuntimeError, match="Gemma4ClippableLinear"):
        strip_multimodal_towers(model)


def linear4bit():
    return type("Linear4bit", (), {})()


def test_lora_targets_are_counted():
    modules = [
        ("model.language_model.layers.0.self_attn.q_proj", linear4bit()),
        ("model.language_model.layers.0.mlp.up_proj", linear4bit()),
        ("model.language_model.norm", object()),
    ]
    assert verify_lora_targets(SimpleNamespace(named_modules=lambda: modules)) == 2


@pytest.mark.parametrize(
    "modules",
    [
        [],
        [("model.language_model.layers.0.q_proj", object())],
        [("model.vision_tower.layers.0.q_proj", linear4bit())],
    ],
)
def test_bad_lora_targets_fail(modules):
    with pytest.raises(RuntimeError):
        verify_lora_targets(SimpleNamespace(named_modules=lambda: modules))
