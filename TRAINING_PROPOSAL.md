# Phase 4 proposal: what to change before any retraining

Status: proposal only. Nothing in this file has been run. Written on 2026-12-07, after the one final test
comparison. Every step below that costs money or GPU time waits for the owner's approval.

## Summary

- On the test split the adapter wins the trained layout and loses everything else. The judge prefers the
  base model on 247 of 250 pairs. A person preferred the base model on 26 of 30 blind pairs.
- A format prompt on the base model, with no training, matches the adapter on layout and is far closer to
  the requested length.
- The cause is the training data, not the training settings. Each target is a caption cut into equal word
  chunks, wrapped in three fixed strings. The model learned those strings and the chunking.
- More training on the same data will not fix this. The proposal is: decide on validation whether the
  format prompt is good enough, and only rebuild the targets and retrain if the owner wants a fine tune
  that beats the prompt.

## What the test run showed

From [`results/eval_test_test_all_t1024_2026-12-07.md`](results/eval_test_test_all_t1024_2026-12-07.md).
250 rows, 61 topics, 95% bootstrap intervals over topics.

| Measure | adapter | base | base with format prompt |
|---|---:|---:|---:|
| Strict format pass | 95.2% | 0.0% | 94.0% |
| Speaking time within 20% of target | 12.8% | 0.8% | 66.0% |
| Mean spoken words (target is 50 s, about 125 words) | 93 | 247 | 135 |
| Hit the 1,024 token cap | 4.0% | 65.2% | 0.0% |
| Style classifier, body only | 27.6% | 34.8% | 31.6% |

- Judge, adapter against base, both orders: adapter wins 0.8% [0.0, 2.0], loses 98.8% [97.2, 100.0].
  The two orders agree on 99.6% of pairs.
- Blind human check: adapter better on 4 of 30 pairs, base on 26. Agreement with the judge: 26 of 30.
- Adapter minus format prompt: strict format +1.2 points [-3.6, 6.1], speaking time -53.2 points
  [-63.2, -42.3].
- Token accuracy on the reference answers, base to adapter: from 60.61% to 98.02% on tokens the template
  fixes, and from 28.48% to 40.11% on the other content tokens.

The validation run on 2026-12-04 gave the same picture (scored privately, not yet committed): strict
format 92.8% against 95.6% for the format prompt, speaking time 11.2% against 60.8%, and 10 of the
adapter's 12 capped rows were repetition loops.

## Why: what the targets teach

From [`results/data_report_2026-12-01.md`](results/data_report_2026-12-01.md) and
[`shorts_ft/data/build.py`](shorts_ft/data/build.py).

- **The style is three fixed strings.** Every source has one body shared by all its styles (1,199 of
  1,199 sources). On validation references, a style classifier reads the style from the full text in 250
  of 250 rows and from the body alone in 59 of 250 (23.6%), the size of the largest class. The body holds
  no style signal, so the model cannot learn one.
- **The payoff and call to action are not script lines.** The payoff is an instruction such as "Lead with
  proof, then explain the mechanism." The call to action is one fixed line per style. The adapter repeats
  both word for word.
- **The beats are caption chunks, not writing.** The builder splits the caption into chunks of 18 to 34
  words. 4,601 of 4,635 checked beats (99.27%) appear word for word in the source. 3,210 of 5,000 scripts
  (64.20%) end mid sentence. 625 of 5,000 (12.50%) contain caption marks such as `[Music]`.
- **More than half the answer is fixed in advance.** The prompt and template determine 647,547 of
  1,171,353 answer tokens (55.28%).
- **Training had already flattened.** Validation loss was 1.4192 at step 100, 1.3990 at step 200, and
  1.3985 at the end (step 282, one epoch, learning rate 1e-4, LoRA rank 16). A second epoch on the same
  targets would fit the same chunks more closely.

## Options

### A. Base model with the format prompt, no training

Use the `base_prompted` arm as the system. Keep the adapter as a documented negative result.

- Cost: nothing to train. Already measured on test: strict format 94.0%, lenient 99.2%, speaking time
  66.0%, no capped rows.
- Gap: the judge has not compared it with the adapter or the base model. That comparison should be made
  on validation, not test, because it decides which system to ship.

### B. Change decoding for the current adapter

Try a repetition penalty or a no-repeat n-gram limit, chosen on validation only.

- Cost: one adapter generation pass on validation, about 70 minutes on a T4 (the validation adapter pass
  took 4,130 s).
- Fixes at most the loops (12 of 250 validation rows hit the cap). It cannot add content, length, or style
  that the targets never had. Low value unless the owner wants to keep this adapter.

### C. Rebuild the targets, then retrain

Make each target a real script: a written hook, a body of complete sentences near 125 words that differs
by style, a payoff that states the point, a call to action, and hashtags that match the topic.

Two ways to get the text:

1. **Rule fixes in the builder, no outside model.** Cut beats at sentence ends, drop caption marks, drop a
   beat that only repeats the title, aim at about 125 words, and match hashtags on whole words (the
   current substring match tags "ai" inside "said"). Cheap and keeps the data local. It does not create
   hooks, payoffs, or style, so the judge result is unlikely to change much.
2. **Targets written by a stronger model from the source text.** This is distillation. It is the only
   option that gives the body a style. Conditions:
   - The writer must not be from the Gemma family, and must not be from the judge's family either, or the
     judge would favour its own writing. If GPT-6 Sol writes, a different judge is needed, and the reverse.
   - The sources are other people's captions with no recorded permission ([`DATA.md`](DATA.md)). Sending
     them to an outside API is the owner's decision.
   - Run a pilot first: about 100 sources, checked by a person on 20 rows before the full set.
   - Rough cost, an estimate from token counts and the unverified $2 / $10 per million price: one call per
     row, about 700 input and 250 output tokens, so about $0.004 per row and about $20 for 5,000 rows,
     more if the model uses reasoning tokens. It would need its own budget, apart from the $20 judge cap.

Retraining after either way: same settings as before to start (LoRA rank 16, one epoch), loss on the
answer only, a checkpoint every 50 steps so a stopped Colab run can resume. The last run took 15,408 s
(4.3 hours) on a T4 for 4,500 rows.

### D. Same data, different settings

More epochs, a higher rank, or a different learning rate. Not recommended. Validation loss had flattened,
and the targets are the problem. This would spend GPU time to fit the template more tightly.

## Recommendation and order

Each step stops for approval.

1. **Judge on validation, no GPU.** Compare `base_prompted` with `base`, and `adapter` with
   `base_prompted`, on the existing validation outputs. Estimate: about $4.50, from the measured $2.2365
   for 250 test pairs in both orders. Validation only, so the result can drive a decision.
2. **If the format prompt is preferred:** make option A the system for Phase 5 (CLI, demo, model card) and
   Phase 6 (README). The adapter stays in the repo as a measured negative result. The project can stop
   here.
3. **If the owner wants a fine tune that beats the prompt:** option C. Start with the rule fixes (C1)
   because they are needed under C2 anyway. Then the C2 pilot, if the owner accepts the data and family
   conditions. Then retrain, measure on validation, and only then one new final test comparison.

## Success rules for any retrained adapter, fixed now

Decided before any new run. Measured on validation first; the test split is used once, at the end.

- Primary: judge win rate against `base_prompted`, both orders, with the win interval above the loss
  interval. Beating the plain base model is no longer enough.
- Strict format pass no more than 3 points below `base_prompted` (95.6% on validation).
- Speaking time within 20% at least as high as `base_prompted` (60.8% on validation).
- Capped rows: at most 2 of 250, and every capped row reported.
- Body-only style classifier above the references' 23.6%, or the style claim is dropped from the README.

## Exploratory numbers, not yet in `results/`

Measured on 2026-12-07 with one-off scripts on the local splits and the test run folder. They explain the
failures above. Before the README cites any of them, they move into `scripts/data_report.py` or
`scripts/score_eval.py` so they carry a date and a commit like every other number.

| Measure | Count |
|---|---:|
| Train answers whose first body beat starts with the title | 4,123 of 4,500 (91.6%) |
| Train answers with a body beat that is only the title | 1,197 of 4,500 (26.6%) |
| Train answers under 100 spoken words | 1,923 of 4,500 (42.7%) |
| Train answers within 20% of 50 s speaking time | 1,807 of 4,500 (40.2%) |
| Train answers with the hashtags `#ai #developer #tech` exactly | 2,373 of 4,500 (52.7%) |
| Train answer bodies with an 8 word run repeated 3 or more times | 8 of 4,500 (0.2%) |
| Adapter test bodies with an 8 word run repeated 3 or more times | 94 of 250 (37.6%) |
| Reference test bodies with an 8 word run repeated 3 or more times | 4 of 250 (1.6%) |
| Adapter test outputs where every body beat is only the title | 21 of 250 (8.4%) |
| Test pairs where the judge preferred the adapter on factual caution (both orders) | 153 of 250 |

The train bodies almost never repeat, so the adapter's loops are not copied from the data. They appear
when greedy decoding runs out of caption-like text to continue. The title-only beats are copied: about a
quarter of train answers contain one.
