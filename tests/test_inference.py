import pytest

from shorts_ft.inference.decoding import DecodingConfig


def test_greedy_is_the_default_and_drops_sampling_settings():
    kwargs = DecodingConfig().generate_kwargs()
    assert kwargs == {"max_new_tokens": 600, "do_sample": False, "repetition_penalty": 1.0}


def test_sampling_settings_are_passed_through():
    kwargs = DecodingConfig(do_sample=True, temperature=0.7, top_p=0.9).generate_kwargs()
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9


@pytest.mark.parametrize(
    "bad",
    [{"max_new_tokens": 0}, {"do_sample": True, "temperature": 0.0}, {"do_sample": True, "top_p": 1.5}],
)
def test_bad_settings_fail(bad):
    with pytest.raises(ValueError):
        DecodingConfig(**bad)


def test_settings_can_be_saved_with_results():
    assert DecodingConfig(seed=7).as_dict()["seed"] == 7
