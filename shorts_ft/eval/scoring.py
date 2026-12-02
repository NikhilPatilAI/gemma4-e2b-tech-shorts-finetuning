"""Turn outputs into numbers. Every rate comes with a 95% interval that resamples topics.

Nothing returned here contains generated text, topics, or references.
"""

from statistics import median
from typing import Any

from shorts_ft.data.parse import parse_reference
from shorts_ft.eval.copying import copy_stats, ngram_index
from shorts_ft.eval.diversity import distinct_n, duplicate_rate, hook_without_topic, self_bleu
from shorts_ft.eval.format_check import check_format, parse_lenient
from shorts_ft.eval.items import EvalItem
from shorts_ft.eval.stats import cluster_bootstrap, outcome_rates, paired_difference
from shorts_ft.eval.style import StyleClassifier, body_text, template_usage
from shorts_ft.eval.timing import timing_stats


def train_index_and_classifiers(
    train_conversations: list[dict[str, Any]], seed: int
) -> tuple[set, StyleClassifier, StyleClassifier]:
    """8-gram index of train bodies, and two style classifiers trained on train references."""
    answers = [row["messages"][2]["content"] for row in train_conversations]
    styles = [
        next(line[7:] for line in row["messages"][1]["content"].splitlines() if line.startswith("Style: "))
        for row in train_conversations
    ]
    bodies = [parse_reference(answer).body for answer in answers]
    full = StyleClassifier(body_only=False, seed=seed).fit(answers, styles)
    body = StyleClassifier(body_only=True, seed=seed).fit(answers, styles)
    return ngram_index(bodies, 8), full, body


def item_values(item: EvalItem, output: dict[str, Any], train_index: set) -> dict[str, Any]:
    text = output["text"]
    result = check_format(text, item.target_seconds)
    timing = timing_stats(text, item.target_seconds)
    copied = copy_stats([body_text(text)], train_index, 8)[0]
    values: dict[str, Any] = {
        "strict_pass": result.strict_pass,
        "lenient_pass": result.lenient_pass,
        **{f"strict_{name}": ok for name, ok in result.strict.items()},
        **{f"lenient_{name}": ok for name, ok in result.lenient.items()},
        "words": timing["words"],
        "estimated_seconds": timing["estimated_seconds"],
        "estimated_within_20_percent": timing["estimated_within_20_percent"],
        "copied_share": copied["copied_share"],
        "longest_copied_words": copied["longest_copied_words"],
        "has_copied_8gram": copied["longest_copied_words"] > 0,
        "hit_token_limit": not output.get("stopped", True),
    }
    values |= {f"template_{name}": used for name, used in template_usage(text, item.style).items()}
    return values


def _rate(values: list[float], clusters: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    return cluster_bootstrap([float(v) for v in values], clusters, n_boot=n_boot, seed=seed)


def score_arm(
    items: list[EvalItem],
    outputs: dict[int, dict[str, Any]],
    train_index: set,
    full: StyleClassifier,
    body: StyleClassifier,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    missing = [item.index for item in items if item.index not in outputs]
    if missing:
        raise ValueError(f"{len(missing)} items have no output")
    texts = [outputs[item.index]["text"] for item in items]
    clusters = [item.cluster for item in items]
    rows = [item_values(item, outputs[item.index], train_index) for item in items]

    def rate(key: str) -> dict[str, Any]:
        return _rate([row[key] for row in rows], clusters, n_boot, seed)

    full_match = [p == item.style for p, item in zip(full.predict(texts), items, strict=True)]
    body_match = [p == item.style for p, item in zip(body.predict(texts), items, strict=True)]
    hooks = [parse_lenient(text).hook for text in texts]
    bodies = [body_text(text) for text in texts]
    longest = [row["longest_copied_words"] for row in rows]
    return {
        "rows": len(items),
        "clusters": len(set(clusters)),
        "format": {key: rate(key) for key in rows[0] if key.startswith(("strict", "lenient"))},
        "timing": {
            "mean_words": sum(row["words"] for row in rows) / len(rows),
            "mean_estimated_seconds": sum(row["estimated_seconds"] for row in rows) / len(rows),
            "estimated_within_20_percent": rate("estimated_within_20_percent"),
        },
        "style": {
            "full_text_match": _rate(full_match, clusters, n_boot, seed),
            "body_only_match": _rate(body_match, clusters, n_boot, seed),
        },
        "template_strings": {name: rate(f"template_{name}") for name in ("hook_prefix", "payoff", "cta")},
        "diversity": {
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
            "body_distinct_2": distinct_n(bodies, 2),
            "duplicate_hook_rate": duplicate_rate(hooks),
            "duplicate_hook_without_topic_rate": duplicate_rate(
                [hook_without_topic(hook, item.topic) for hook, item in zip(hooks, items, strict=True)]
            ),
            "self_bleu": self_bleu(texts, groups=clusters) if len(set(clusters)) > 1 else None,
            "body_self_bleu": self_bleu(bodies, groups=clusters) if len(set(clusters)) > 1 else None,
        },
        "copying": {
            "rows_with_copied_8gram": rate("has_copied_8gram"),
            "mean_copied_share": sum(row["copied_share"] for row in rows) / len(rows),
            "median_longest_copied_words": median(longest),
            "max_longest_copied_words": max(longest),
        },
        "hit_token_limit": rate("hit_token_limit"),
    }


PAIRED_KEYS = ("strict_pass", "lenient_pass", "estimated_within_20_percent", "has_copied_8gram")


def compare_arms(
    items: list[EvalItem],
    focus: dict[int, dict[str, Any]],
    other: dict[int, dict[str, Any]],
    train_index: set,
    full: StyleClassifier,
    body: StyleClassifier,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Focus minus other on the same items, with topic-clustered intervals."""
    clusters = [item.cluster for item in items]
    a = [item_values(item, focus[item.index], train_index) for item in items]
    b = [item_values(item, other[item.index], train_index) for item in items]
    result = {
        key: paired_difference(
            [float(r[key]) for r in a], [float(r[key]) for r in b], clusters, n_boot=n_boot, seed=seed
        )
        for key in PAIRED_KEYS
    }
    for name, model in (("style_body_only_match", body), ("style_full_text_match", full)):
        matches = []
        for outputs in (focus, other):
            predicted = model.predict([outputs[item.index]["text"] for item in items])
            matches.append([float(p == item.style) for p, item in zip(predicted, items, strict=True)])
        result[name] = paired_difference(matches[0], matches[1], clusters, n_boot=n_boot, seed=seed)
    return result


def score_judge(judged: list[dict[str, Any]], n_boot: int = 10000, seed: int = 0) -> dict[str, Any]:
    clusters = [row["cluster"] for row in judged]
    criteria = sorted({name for row in judged for name in row["criteria"]})
    return {
        "items": len(judged),
        "overall": outcome_rates([row["outcome"] for row in judged], clusters, n_boot=n_boot, seed=seed),
        "orders_agree": cluster_bootstrap(
            [float(row["orders_agree"]) for row in judged], clusters, n_boot=n_boot, seed=seed
        ),
        "criteria": {
            name: outcome_rates([row["criteria"][name] for row in judged], clusters, n_boot=n_boot, seed=seed)
            for name in criteria
        },
        "cost_usd": sum(row.get("cost_usd", 0.0) for row in judged),
    }
