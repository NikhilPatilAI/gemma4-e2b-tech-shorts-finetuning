"""Style adherence.

The classifier is trained on train reference scripts. On this data the five styles differ only in
three template strings, so the full text classifier mostly checks for those strings. The body only
classifier removes them. Both are reported, with the template string usage itself.
"""

import re
from typing import Any

from shorts_ft.data.styles import STYLE_SPECS
from shorts_ft.eval.format_check import parse_lenient

_SPECS = {spec.name: spec for spec in STYLE_SPECS}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def body_text(text: str) -> str:
    """The spoken beats without the one that repeats the hook. Falls back to the script or the text."""
    script = parse_lenient(text)
    hook = _norm(script.hook)
    beats = [beat.text for beat in script.beats if _norm(beat.text) != hook]
    if beats:
        return " ".join(beats)
    return script.sections.get("SCRIPT") or text


def template_usage(text: str, style: str) -> dict[str, bool]:
    spec = _SPECS[style]
    script = parse_lenient(text)
    return {
        "hook_prefix": script.hook.startswith(spec.hook_prefix),
        "payoff": _norm(script.sections.get("PAYOFF", "")) == _norm(spec.payoff),
        "cta": _norm(script.sections.get("CTA", "")) == _norm(spec.cta),
    }


class StyleClassifier:
    def __init__(self, body_only: bool, seed: int) -> None:
        self.body_only = body_only
        self.seed = seed
        self.vectorizer: Any = None
        self.model: Any = None

    def _view(self, texts: list[str]) -> list[str]:
        return [body_text(text) if self.body_only else text for text in texts]

    def fit(self, texts: list[str], labels: list[str]) -> "StyleClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        features = self.vectorizer.fit_transform(self._view(texts))
        self.model = LogisticRegression(max_iter=2000, random_state=self.seed).fit(features, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.model.predict(self.vectorizer.transform(self._view(texts))))

    def accuracy(self, texts: list[str], labels: list[str]) -> float:
        predicted = self.predict(texts)
        return sum(p == y for p, y in zip(predicted, labels, strict=True)) / len(labels)
