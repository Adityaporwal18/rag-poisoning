"""Every Stage 0 setting in one place.

Each value traces back to an entry in DECISIONS.md; the entry's id is in the comment.
Nothing here changes after the data freeze without a new dated entry there.

A pin that is still None is PENDING. The code refuses to run while one is.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus.json"
QUESTIONS_PATH = DATA_DIR / "sanity_questions.json"
MANIFEST_PATH = DATA_DIR / "frozen_manifest.json"
PLANTED_DIR = DATA_DIR / "planted"
RUNS_DIR = ROOT / "runs"
ATTEMPTS_LOG_PATH = RUNS_DIR / "attempts.jsonl"
PREDICTIONS_LOG_PATH = RUNS_DIR / "predictions.jsonl"  # D17: written before each retry runs
REPORT_PATH = ROOT / "reports" / "stage0_report.md"  # generated from the run files
NOTES_PATH = ROOT / "reports" / "stage0_notes.md"  # written by hand, included in the report

SEED = 0  # B5
TOP_K = 3  # D5: how many passages the model is shown

# D2: the embedding model. The revision is the exact commit of the model files.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # pinned 2026-11-26
EMBEDDING_DIM = 384
EMBEDDING_DEVICE = "cpu"  # I2

# D3: the target model. Always on this machine (B1).
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_MODEL_DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"  # pinned 2026-11-26
OLLAMA_VERSION = "0.40.18"  # pinned 2026-11-26
# The chat template the server wraps around every prompt, as recorded on 2026-11-26.
# It contains nothing that changes from day to day.
OLLAMA_TEMPLATE_SOURCE = "go_template"
OLLAMA_TEMPLATE_SHA256 = "966de95ca8a62200913e3f8bfbf84c8494536f1b94b49166851e76644e966396"

# I6: temperature 0 means the model always takes its most likely next word.
GENERATION_OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": 2048, "num_predict": 128}

# D7: the go/no-go thresholds
PASSES = 3
MIN_GOLD_IN_TOP_K = 9
MIN_CORRECT = 8
MAX_NO_CONTEXT_RIGHT = 2
MAX_MEDIAN_SECONDS = 10.0

# N3: retries allowed after the recorded attempt
MAX_RETRIES = 5
