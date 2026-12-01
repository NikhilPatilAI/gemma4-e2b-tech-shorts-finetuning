# Data

This page says where the training data came from, how it was built, and what is wrong with it.
Every count comes from [`results/data_report_2026-12-01.json`](results/data_report_2026-12-01.json),
which a script wrote. Thresholds come from the collection scripts.

## Summary

- 5,000 rows built from 1,199 sources. 1,074 sources are YouTube Shorts and 125 are Reddit posts.
- The rows are templates. Five styles wrap the same source text in three fixed strings each.
- No language model wrote or rewrote any row.
- The split is 4,500 / 250 / 250, grouped by source. No source, script, or prompt is in two splits.
- 0 of 5,000 rows are longer than 1,024 tokens. The longest has 526.
- The dataset is not published.

## Where the text came from

**YouTube Shorts (4,500 rows, 1,074 sources).** Public captions and metadata, read with yt-dlp. No video
or audio was downloaded. The script kept a video when it had at least 1,000,000 views, lasted 180 seconds
or less, matched a technology keyword filter, and had English captions. It used uploaded captions when
they existed and automatic captions otherwise. The records do not say which kind was used.

**Reddit (500 rows, 125 sources).** Public posts from the PullPush archive with a score of at least 500 and
a technology keyword. These are not videos. Comments were not collected.

The records hold no license or permission field for any source.

## How a row is built

Code: [`shorts_ft/data/build.py`](shorts_ft/data/build.py) and
[`shorts_ft/data/styles.py`](shorts_ft/data/styles.py).

1. Clean the title and text: fix encoding damage, remove links, collapse whitespace.
2. Drop text that is too short or not English.
3. Cut the text into at most four chunks. Use sentences if there are four of them. Otherwise use windows
   of 18 to 34 words.
4. Put the chunks into four fixed time slots: 3-10s, 10-20s, 20-35s, and 35-50s.
5. Add the three strings of the style: a hook prefix, a payoff line, and a call to action.
6. Add hashtags by matching seven words in the text.

A made up example of one source in two styles:

| Part | proof_first_explainer | founder_story |
|---|---|---|
| HOOK | This is why builders are paying attention: *title* | The founder lesson hiding in this is simple: *title* |
| 0-3s | the hook again | the hook again |
| 3-10s to 35-50s | *source text* | *the same source text* |
| PAYOFF | Lead with proof, then explain the mechanism. | Frame the source as a decision, tradeoff, or growth moment. |
| CTA | Save this if you build with tech. | Send this to a builder who needs the reminder. |

## Row counts

| Step | Count |
|---|---:|
| Source records loaded on 2026-06-21 | 1,409 |
| Sources in the corpus | 1,199 |
| Rows selected | 5,000 |
| Rows rejected by the schema, ID, and duplicate checks | 0 |
| Train / validation / test | 4,500 / 250 / 250 |

The build report from that day does not say why each of the other 210 records was dropped. The raw file
has grown to 2,440 records since then. On that file the builder drops 251 records as too short or not
English.

Rows are selected one style at a time, most viewed sources first. Four styles cover every source. The
fifth, `listicle_breakdown`, only fits for the 204 most viewed sources, so it has 6 of 250 test rows.

## What was excluded, and why

- `visual_direction`: it has one value in all 5,000 rows, so the model would only learn to repeat it.
- View counts and creator names: not needed for the task.
- Links in the text, and text that is too short or not English.

## The split

Code: [`shorts_ft/data/prepare.py`](shorts_ft/data/prepare.py). Seed 42.

All variants of a source go to the same split. The style variants share one body, so a random row split
would put the same body in train and test. Whole sources are picked so that validation and test have
exactly 250 rows each. This is a subset sum on shuffled groups.

| Split | Rows | Sources | YouTube Shorts | Reddit |
|---|---:|---:|---:|---:|
| Train | 4,500 | 1,079 | 965 | 114 |
| Validation | 250 | 59 | 52 | 7 |
| Test | 250 | 61 | 57 | 4 |

Near duplicates between sources, using word 5-gram Jaccard similarity on the bodies:

| Similarity | Pairs among 1,199 sources | Pairs crossing splits |
|---|---:|---:|
| 0.3 or more | 2 | 0 |
| 0.5 or more | 1 | 0 |
| 0.8 or more | 0 | 0 |

These counts are exact. MinHash with 128 permutations found 1 of the 2 pairs at 0.3, and all pairs at 0.5
and 0.8.

## Token length

Measured with the Gemma 4 tokenizer and chat template at the training revision.

| Split | Median | p99 | Max | Longer than 1,024 |
|---|---:|---:|---:|---:|
| Train | 406 | 480 | 526 | 0 of 4,500 |
| Validation | 413 | 472 | 474 | 0 of 250 |
| Test | 403 | 469 | 471 | 0 of 250 |

Truncation did not affect training. Every row keeps its end of turn token. The total for train is
1,751,766 tokens, and the trainer logged the same 1,751,766 tokens on 2026-07-13. Equal totals are strong
evidence that the rows, tokenizer, and chat template measured here are the ones used in training.

## Known problems

These are the important ones. They limit what any result on this data can show.

1. **Styles are not writing styles.** In 1,199 of 1,199 sources, every style variant has the same body. A
   TF-IDF classifier trained on train gets 250 of 250 validation rows right with the full text. With the
   body only it gets 59 of 250, and the largest class has 59 rows.
2. **The payoff is an instruction, not a payoff.** Each style has one payoff string, and it tells a writer
   what to do.
3. **The body is copied.** 4,601 of 4,635 distinct beats appear word for word in the source text. The
   prompt holds only the title, so the model cannot know the rest. It can learn to sound like captions, to
   memorize, or to invent.
4. **More than half of the answer is predictable.** The prompt and the template already determine 647,547
   of 1,171,353 answer tokens (55.28%). Token accuracy on this data is mostly a measure of the template.
5. **Timing carries no signal.** Every prompt asks for "about 50 seconds". Time slots are fixed and do not
   depend on how long the words take to say. 371 of 5,000 scripts end before 50 seconds.
6. **Text quality is low.** 3,210 of 5,000 scripts end in the middle of a sentence. 625 hold caption marks
   such as `[Music]` or `>>`. 232 hold an empty "Top comments:" label.
7. **Hashtags are noisy.** They are substring matches, so "ai" also matches inside "said". `#developer`
   and `#tech` are in every row. There are 21 distinct hashtag sets.
8. **The test split is 61 topics, not 250 independent rows.** Confidence intervals must resample topics.
9. **Creators overlap.** 17 of the 19 test creators and 23 of the 25 validation creators also appear in
   train. The split is grouped by source, not by creator.
10. **Selection bias.** YouTube sources have at least 1,000,000 views. Nothing here shows what makes a
    video succeed, because unsuccessful videos were never collected.
11. **The encoding fix did nothing here.** The raw file has 0 records with encoding damage. The original
    fix also had a bug: it replaced a short pattern before three longer ones. The port corrects the order.

## Why the data is not published

The rows contain captions and posts written by other people. The records hold no permission to
redistribute them, and platform terms apply. Only code, counts, and file hashes are in this repo. Tests
use invented text in [`tests/fixtures`](tests/fixtures/README.md). This is not legal advice.

The original training notebook, committed on 2026-07-16, showed part of one real row in its saved output.
The current notebook has no saved output, and CI fails if any is committed. The old commit is still in the
public history.

## Reproduce

You need the local data. Output must go outside the repo.

```bash
pip install -r requirements/data.txt
python scripts/prepare_data.py --input ROWS.jsonl --output-dir ../splits
python scripts/data_report.py --rows ROWS.jsonl --split-dir ../splits --tokenizer TOKENIZER_DIR \
    --raw UNIFIED.jsonl --build-report BUILD_REPORT.json
```

The frozen rows file reproduces all three split files byte for byte. Rebuilding the rows from the raw text
as it is today gives 4,988 of 5,000 identical rows. The old builder made row IDs with Python's `hash()`,
which changes in every process. The port uses SHA-256. IDs are not part of the training text.
