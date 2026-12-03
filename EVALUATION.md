# Evaluation protocol

Written on 2026-12-02, before any model output was scored. The rules below are fixed. If one changes,
the change is a new commit with the reason, and every result says which commit scored it.

## The question

Does the LoRA adapter make `google/gemma-4-E2B-it` write better short technology scripts than the
same model without it? And how much of any gain could a format prompt or a fixed template give for free?

## Data rules

- Every decision (decoding, prompts, rules, thresholds) is made on the validation split or before any run.
- The 250 row test split is run once per final comparison. The notebook refuses a second test run and
  refuses a partial one.
- The test split has 61 topics. The style variants of a topic share one body, so they are not
  independent. Every interval resamples topics, not rows.
- `listicle_breakdown` has 6 test rows. No per-style claim is made for it.

## What is compared

All model arms use one loaded 4 bit model at revision `9dbdf8a839e4`. Base arms switch the adapter off
on the same weights.

| Arm | What it is |
|---|---|
| `adapter` | base model plus the adapter, with the exact training prompt |
| `base` | base model alone, with the exact training prompt |
| `base_prompted` | base model with the training prompt plus a written layout and a one line meaning per style |
| `template` | Python that fills the style template with generic filler. No model. |
| `reference` | the dataset's reference answer |

The format prompt is `FORMAT_GUIDE` in [`shorts_ft/eval/arms.py`](shorts_ft/eval/arms.py). It names
the sections and time slots. It does not give the exact hook prefixes or calls to action.

## Decoding

Greedy, at most 1,024 new tokens (2.9 times the longest reference answer), repetition penalty 1.0, stop
tokens `<eos>`, `<turn|>`, `<|tool_response>`, seed 42. Every setting is passed explicitly, so neither
arm inherits the model's default sampling (`top_k=64`). A row that reaches 1,024 tokens counts as cut off.

## Metrics

**Primary**, decided now:

1. Judge win rate of `adapter` against `base` on the test split, counting a win only when both orders
   agree, with a 95% interval over topics.
2. Strict format pass rate, `adapter` minus `base`, on the same items, with a 95% interval over topics.

A primary result supports "fine tuning helped" only if its interval excludes zero (for 1: the win rate
interval lies above the loss rate interval).

**Secondary**: everything else below. They describe the change. They do not decide the question.

| Metric | Rule |
|---|---|
| Strict format | The exact trained layout: `HOOK`, `SCRIPT` with `a-bs:` beats, `PAYOFF`, `CTA`, `HASHTAGS`, nothing else. At least 3 beats, starting at 0, each starting where the last ended. The last beat ends within 10% of the requested length. 2 to 5 unique hashtags. |
| Lenient format | The five sections in order under any heading style (markdown, emoji, synonyms such as "Call to action", one framing word such as "The Script" or "Suggested Hashtags"). The hook, payoff, and call to action may instead be upper case labels of timed beats (`[0:35 - 0:45] THE PAYOFF`); a hook given that way may come after the SCRIPT heading. At least 2 timed beats in any common format (`3-10s`, `0:03-0:10`, `(3 - 10 seconds)`) with rising start times. The last beat ends within 20% of the requested length. At least one hashtag. |
| Speaking time | Spoken words in the beats at 2.5 words per second. Share within 20% of the requested length. |
| Style | TF-IDF (1-2 grams) plus logistic regression, trained on the train references. Reported twice: on the full text, and on the body only (beats without the one that repeats the hook). On this data the full text version mostly detects the three template strings. The classifier's accuracy on the references of the split is the ceiling. |
| Template strings | Share of outputs that use the requested style's exact hook prefix, payoff, and call to action. |
| Diversity | Distinct 1-grams and 2-grams, the share of repeated hooks with the topic removed, and self-BLEU (BLEU-4, method 1 smoothing) on full text and on bodies. Self-BLEU compares each text only with texts of other topics, because the style variants of one topic share a body. |
| Copying | Share of outputs whose body has an 8-word run that also appears in a train reference body. The train targets are copied captions, so this checks for memorization. |
| Loss | Loss, perplexity, and token accuracy on the reference answers, masked as in training. Split into tokens the prompt and template already determine and content tokens. On the full validation split the adapter's row mean loss must reproduce the logged 1.3985 (a check of the scorer, not a result). |

## Judge

GPT-6 Sol on Microsoft Foundry. Not a Gemma or Gemini model. Responses API with a strict JSON schema.
Reasoning effort low.

- Rubric in [`shorts_ft/eval/judge.py`](shorts_ft/eval/judge.py): hook, structure and timing, requested
  style, clarity for a beginner, factual caution, then overall. It tells the judge that length and
  position mean nothing.
- Every pair is judged twice with the scripts swapped. A win needs both orders to pick the same
  script. Everything else is a tie. The report shows how often the two orders agreed.
- Total judge spending is capped at $20 for the whole project. The cap uses $2 per million input
  tokens and $10 per million output tokens, the price the owner gave for the deployment (not yet
  checked against an invoice). Every paid call is written down
  before the next one, so the cap holds across stopped and resumed runs.
- Known judge biases: position (handled by the two orders), length (named in the rubric and visible
  in the word counts), and self preference (not a risk here, the judge is from another family).

## Human check

30 random test pairs of `adapter` against `base`, shown blind and in random order by
`scripts/human_check.py`. Reported: the human win rate, and agreement with the judge on the same
30 pairs (raw and Cohen's kappa).

## Grounding

The README claimed that verified facts in the prompt "substantially reduced unsupported technology
claims". The test: 30 topics with 4 textbook facts each
([`grounding_topics.json`](shorts_ft/eval/grounding_topics.json)). Each model writes one script per
topic with and without the fact brief, nothing else changes. The judge sees the brief in both cases
and labels every factual claim as supported, common knowledge, unsupported, or contradicted. Reported:
the share of scripts with at least one unsupported or contradicted claim, and the paired difference.
If the difference interval includes zero, the README sentence is removed.

## Order of work

1. 10 prompt smoke test on validation: checks the pipeline, timing, and cost per judge call.
2. Stop. The owner approves the full runs and the judge budget.
3. Full validation run (loss check against 1.3985).
4. One full test run. Judge, human check, grounding.
5. Report every number, including the ones that went the wrong way.

## Changes to this protocol

- 2026-12-02, before any model output was scored: self-BLEU now compares a text only with texts of
  other topics. A dry run of the reference arm on validation gave 0.979, because every reference has a
  style twin with the same body. With topics as groups it gives 0.368 on full text and 0.051 on bodies.
- 2026-12-03: the owner reviewed and approved the 30 grounding fact briefs, and gave the judge price.
- 2026-12-03, after the 10 prompt validation smoke test and before any test run: a beat's spoken words
  now include the lines under its timestamp (stage directions in brackets, tables, and later headings
  excluded). The base model writes each beat as a timestamp line followed by voiceover lines, so the old
  rule counted about 60 words for outputs of about 350. Reference scripts are unaffected.
- 2026-12-03, from the same smoke test: the token cap rises from 640 to 1,024. The base model reached 640
  on 10 of 10 prompts, so its format and timing scores partly measured the cap. Run folders now carry
  the cap in their name, so runs with different caps never mix.
- 2026-12-03, from the second validation smoke test (cap 1,024) and before any test run, approved by the
  owner: the lenient section rule also reads markdown headings with emoji and one framing word, and
  upper case section labels on timed beats. The base model passed lenient format on 0 of 10 prompts,
  yet every output had timed beats and wrote all five parts as `### 🎬 **The Script**`,
  `**[0:00 - 0:03] HOOK (...)**`, `**[0:35 - 0:45] THE PAYOFF (...)**`, and `### #️⃣ **Hashtags**`. The
  parser found none of the headings. A section label is no longer counted as spoken words. The strict
  rule is unchanged.
