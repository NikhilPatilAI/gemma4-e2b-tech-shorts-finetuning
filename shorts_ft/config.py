"""Fixed values shared by training, evaluation, and inference."""

MODEL_ID = "google/gemma-4-E2B-it"

# The notebook did not pin a revision. Training ran on 2026-07-13. This is the last commit on the
# model repo before that date. The chat template changed on 2026-07-15 and the tokenizer on
# 2026-11-03, so loading "main" today would not match training.
MODEL_REVISION = "9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf"

ASSISTANT_HEADER = "<|turn>model\n"
# From generation_config.json at MODEL_REVISION: <eos>, <turn|>, <|tool_response>. Pad is <pad>.
STOP_TOKEN_IDS = (1, 106, 50)
PAD_TOKEN_ID = 0
MAX_LENGTH = 1024
SEED = 42

STYLES = (
    "proof_first_explainer",
    "contrarian_warning",
    "developer_lesson",
    "founder_story",
    "listicle_breakdown",
)

SPLIT_ROWS = {"train": 4500, "validation": 250, "test": 250}

# Hashes of the exact split files. They let a run prove which data it used without publishing it.
SPLIT_SHA256 = {
    "train": "140610eb775804665c0bc052a59b7fff156dc1ada842580d1ae2236635c967e2",
    "validation": "a8d7bc83b3d2c07820ecabcf1662ab40024936069c39a4ba1a5966de0ab95041",
    "test": "ee3282bef268973944aa6071a3faed36dfbcd8f13f9014c721c8f25d61802e61",
}
