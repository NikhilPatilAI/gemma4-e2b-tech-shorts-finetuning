import re

import pytest

from shorts_ft.config import ASSISTANT_HEADER


class WordTokenizer:
    """Stand-in tokenizer: one token per word or symbol, with the Gemma turn markers as single tokens."""

    pattern = re.compile(r"<\|turn>|<turn\|>|<bos>|\w+|[^\w\s]|\n")

    def __init__(self):
        self.vocab = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, enable_thinking) == (False, False)
        text = "<bos>"
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            text += f"<|turn>{role}\n{message['content']}<turn|>\n"
        return text + (ASSISTANT_HEADER if add_generation_prompt else "")

    def ids(self, text):
        return [self.vocab.setdefault(m.group(), len(self.vocab)) for m in self.pattern.finditer(text)]

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return self.ids(text)

    def __call__(self, text, return_offsets_mapping=False):
        result = {"input_ids": self.ids(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [m.span() for m in self.pattern.finditer(text)]
        return result


@pytest.fixture
def word_tokenizer():
    return WordTokenizer()
