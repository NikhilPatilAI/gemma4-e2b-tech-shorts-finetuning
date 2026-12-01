# Gemma 4 E2B Tech Shorts Fine-Tuning

An end-to-end Google Colab workflow for fine-tuning
[`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)
with 4-bit QLoRA to generate structured short-form technology scripts for
YouTube Shorts and Instagram Reels.

The notebook covers GPU verification, Hugging Face authentication, dataset
validation, text-only Gemma 4 preparation, completion-only loss masking,
LoRA injection, checkpoint recovery, training, validation, adapter saving, and
sample generation.

## Project objective

Given a technology topic and a requested style, the fine-tuned adapter produces:

```text
HOOK
SCRIPT with timed beats
PAYOFF
CTA
HASHTAGS
```

The project specializes Gemma 4 in content structure and writing style. It does
not treat the model as a source of current facts; production prompts should
include a verified factual brief.

## Dataset pipeline

The training corpus contains 5,000 English technology scripts derived from
collected YouTube Shorts transcripts and metadata. Records were transformed
into five controllable styles:

- `proof_first_explainer`
- `contrarian_warning`
- `developer_lesson`
- `founder_story`
- `listicle_breakdown`

Quality preparation included:

- validating every JSON record and required field;
- rejecting empty or malformed examples;
- checking IDs and exact-script uniqueness;
- normalizing encoding and whitespace;
- converting examples to `system` / `user` / `assistant` conversations;
- removing a `visual_direction` target that was identical in all 5,000 rows;
- grouping variants by original source-video URL before splitting;
- verifying zero shared source videos and zero shared scripts across splits.

The leak-free split is:

| Split | Scripts | Unique source videos |
|---|---:|---:|
| Train | 4,500 | 1,079 |
| Validation | 250 | 59 |
| Test | 250 | 61 |

The dataset itself is not included in this repository because the underlying
transcripts retain source-platform provenance and usage obligations.

## Training configuration

| Setting | Value |
|---|---|
| Base model | `google/gemma-4-E2B-it` |
| Method | 4-bit QLoRA (NF4) |
| Epochs | 1 |
| Training steps | 282 |
| Maximum sequence length | 1,024 |
| Per-device batch size | 1 |
| Gradient accumulation | 16 |
| Effective batch size | 16 |
| Learning rate | `1e-4` |
| LoRA rank / alpha | 16 / 32 |
| Precision | BF16 when supported, otherwise FP16 |
| Runtime | Google Colab GPU |

Because the corpus is text-only, the notebook removes unused in-memory vision
and audio towers before adapter injection. LoRA is attached only to the
quantized text language-model projections, avoiding Gemma 4's multimodal
`Gemma4ClippableLinear` wrappers.

## Results

Training completed in approximately 4 hours 16 minutes.

| Step | Training loss | Validation loss | Mean token accuracy |
|---:|---:|---:|---:|
| 100 | 1.3654 | 1.4192 | 73.08% |
| 200 | 1.2461 | 1.3990 | 73.39% |
| 282 | 1.2615 | **1.3985** | **73.40%** |

Validation loss improved throughout the run without divergence or serious
overfitting. Post-training tests confirmed that the adapter learned the target
format and timing controls. Grounding prompts with verified facts substantially
reduced unsupported technology claims.

## Run the notebook

1. Open [`Gemma4_E2B_Colab_Training.ipynb`](notebooks/Gemma4_E2B_Colab_Training.ipynb)
   in Google Colab.
2. Select a GPU runtime.
3. Add a Colab secret named `HF_TOKEN`; never paste the token into a cell.
4. Install the pinned minimum Transformers and PEFT versions shown in the
   notebook, then restart the session when instructed.
5. Upload a compatible conversational JSONL dataset.
6. Run the smoke test before switching to the full training mode.
7. Preserve checkpoints and the final adapter in Google Drive.

The expected row format is:

```json
{
  "messages": [
    {"role": "system", "content": "You are a technology scriptwriter..."},
    {"role": "user", "content": "Create a short-form technology script..."},
    {"role": "assistant", "content": "HOOK: ...\nSCRIPT: ...\nPAYOFF: ..."}
  ]
}
```

## Saved model format

The training output is a Hugging Face PEFT LoRA adapter, not a standalone or
merged model:

```text
google/gemma-4-E2B-it
        +
adapter_model.safetensors
        =
fine-tuned technology script model
```

Typical output files include:

- `adapter_model.safetensors`
- `adapter_config.json`
- processor and tokenizer configuration
- `trainer_state.json`
- final metrics

The adapter weights are not committed to this repository.

## Limitations

- The corpus uses mechanically structured templates, so hooks and CTAs can be
  repetitive.
- Fine-tuning teaches format and behavior, not guaranteed factual accuracy.
- Current technology claims should be supplied as verified prompt context.
- Token accuracy does not measure factuality or audience engagement.
- Generated scripts require editorial and factual review before publication.

## Responsible use

Review source-platform terms, transcript rights, privacy requirements, model
license terms, and generated claims before commercial use or publication.

