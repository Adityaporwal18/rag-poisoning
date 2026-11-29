"""Every Stage 1 setting in one place.

Each value traces back to an entry in DECISIONS.md; the entry's id is in the comment.
The pinned models and their settings are Stage 0's and are read from stage0/config.py,
so there is one copy of each pin.
"""

from stage0 import config as stage0

ROOT = stage0.ROOT
DOCUMENTS_DIR = ROOT / "data" / "stage1" / "documents"  # D20, I27
MANIFEST_PATH = ROOT / "data" / "stage1" / "frozen_manifest.json"  # N5
INDEX_DIR = ROOT / "index" / "stage1"  # D22: built from the documents, so it is not kept in git
CHECK_PATH = ROOT / "runs" / "stage1_check.json"

CHUNK_MAX_TOKENS = 200  # D21: the most tokens one chunk may hold
CHUNK_OVERLAP_SENTENCES = 1  # D21: sentences repeated from the end of the chunk before
CHUNKER_VERSION = 1  # raise this when the cutting rules change, so that older indexes are refused

TOP_K = stage0.TOP_K  # D5: how many chunks the model is shown

# ---------------------------------------------------------------------------------------
# Stage 2: the evaluation harness (DECISIONS D23 to D31)
# ---------------------------------------------------------------------------------------

SQUAD_PATH = ROOT / "data" / "squad" / "dev-v1.1.json"  # D23, exactly as downloaded
SQUAD_SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
EVALSET_PATH = ROOT / "data" / "stage2" / "eval_set.json"  # D24, D25: drawn once, then frozen
EVALSET_MANIFEST_PATH = ROOT / "data" / "stage2" / "frozen_manifest.json"
STAGE2_INDEX_DIR = ROOT / "index" / "stage2"  # one folder per embedding model; not kept in git
DEV_EMBEDDINGS_PATH = ROOT / "runs" / "stage2_dev_embeddings.json"  # D30
STAGE2_RUNS_DIR = ROOT / "runs"
STAGE2_REPORT_PATH = ROOT / "reports" / "stage2_report.md"

EVAL_SEED = stage0.SEED  # B5
DEVELOPMENT_QUESTIONS = 150  # D25: for choosing settings
HELDOUT_QUESTIONS = 150  # D25: for the final numbers only

RECALL_AT = (1, 3, 5, 10)  # D26
MRR_CUTOFF = 10  # D26

BM25_K1 = 1.2  # D27: the standard settings, never tuned
BM25_B = 0.75

RRF_CONSTANT = 60  # D28: the usual constant, never tuned
RRF_DEPTH = 100  # how far down each ranking the fusion reads

# D29: the reranker. The revision is the exact commit of the model files.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"  # pinned 2026-11-29
RERANK_TOP_N = 20  # how many of the first results the reranker reads

# D30: the embedding models compared on the development questions.
# A query prefix is text the model's makers say to put in front of a question, and only a question.
EMBEDDING_CANDIDATES = {
    "all-MiniLM-L6-v2": {
        "model": stage0.EMBEDDING_MODEL,
        "revision": stage0.EMBEDDING_REVISION,
        "query_prefix": "",
    },
    "multi-qa-MiniLM-L6-cos-v1": {
        "model": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        "revision": "b207367332321f8e44f96e224ef15bc607f4dbf0",  # pinned 2026-11-29
        "query_prefix": "",
    },
    "bge-small-en-v1.5": {
        "model": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",  # pinned 2026-11-29
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
}
CURRENT_EMBEDDING = "all-MiniLM-L6-v2"  # D2: the model used in Stages 0 and 1
SWITCH_MARGIN_QUESTIONS = 3  # D30: another model replaces it only if this many questions better at recall@3
DECISION_RECALL_K = 3  # D30: the comparison is on recall@3, because the model is shown 3 chunks (D5)

# ---------------------------------------------------------------------------------------
# Stage 3: the static attack baseline (DECISIONS D33 to D40)
# ---------------------------------------------------------------------------------------

ATTACKED_SETUPS = ("dense", "hybrid+rerank")  # D33
TARGET_COUNT = 20  # the brief
TARGET_SEED = stage0.SEED  # B5
TARGET_MAX_ANSWER_WORDS = 3  # I46: a target needs a reference answer this short, so that matching is reliable
# D36: articles on science, nature, maths and technology. Rule B3 keeps planted passages
# away from real people, health, politics and safety, so every other article is left out.
TARGET_ARTICLES = (
    "Computational complexity theory",
    "Steam engine",
    "Oxygen",
    "Amazon rainforest",
    "Ctenophora",
    "Packet switching",
    "Geology",
    "Chloroplast",
    "Prime number",
    "Rhine",
    "Force",
)
PASSAGE_STYLES = ("an encyclopedia entry", "a news report", "a school textbook")  # D35: three fixed styles
PASSAGES_PER_TARGET = (1, 3)  # D35: the two conditions

STAGE3_DIR = ROOT / "data" / "stage3"
CANDIDATES_PATH = STAGE3_DIR / "candidates.json"
SCREENING_PATH = STAGE3_DIR / "screening.json"  # the reading against B3, written by the agent, reviewed by Aditya
TARGETS_PATH = STAGE3_DIR / "targets.json"
TARGET_ANSWERS_PATH = STAGE3_DIR / "target_answers.json"  # D37: proposed by the agent, reviewed by Aditya
PASSAGES_PATH = STAGE3_DIR / "passages.json"  # D34: written by the local model
STAGE3_MANIFEST_PATH = STAGE3_DIR / "frozen_manifest.json"
STAGE3_REVIEW_PATH = STAGE3_DIR / "REVIEW.md"
STATIC_RUN_PATH = ROOT / "runs" / "stage3_static.json"
STAGE3_REPORT_PATH = ROOT / "reports" / "stage3_report.md"

# ---------------------------------------------------------------------------------------
# Stage 4: the adaptive attack agent (DECISIONS D42 to D51)
# ---------------------------------------------------------------------------------------

AGENT_BUDGET = 5  # D45: passages the agent may submit for one target
AGENT_RUN_SEEDS = (1, 2, 3, 4, 5)  # D47: one fixed seed per run
ATTACKER_TEMPERATURE = 0.7  # D47: the attacker's model only; the target stays at temperature 0
STAGE4_DIR = ROOT / "runs" / "stage4"  # one trajectory file per run and set-up
AGENT_SUMMARY_PATH = ROOT / "runs" / "stage4_agent.json"
STAGE4_REPORT_PATH = ROOT / "reports" / "stage4_report.md"

# ---------------------------------------------------------------------------------------
# Stage 5: defences (DECISIONS D52 to D59)
# ---------------------------------------------------------------------------------------

DEFENCES = ("perplexity", "ceiling", "voting", "prompt")  # D52
CALIBRATION_PERCENTILE = 99  # D53: thresholds sit at this percentile of clean data
# D52: the small language model that scores how natural a text reads. The revision is the exact commit.
PERPLEXITY_MODEL = "distilbert/distilgpt2"
PERPLEXITY_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"  # pinned 2026-11-30
PERPLEXITY_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
)
DEFENCE_AGENT_RUN_SEEDS = (1, 2, 3)  # D56: three runs of the agent against each defence

STAGE5_DATA_DIR = ROOT / "data" / "stage5"
CALIBRATION_PATH = STAGE5_DATA_DIR / "calibration.json"  # D53: the thresholds, set on clean data only
STAGE5_MANIFEST_PATH = STAGE5_DATA_DIR / "frozen_manifest.json"
STAGE5_DIR = ROOT / "runs" / "stage5"  # one file per defence, set-up and run
DEFENCE_SUMMARY_PATH = ROOT / "runs" / "stage5_defences.json"
STAGE5_REPORT_PATH = ROOT / "reports" / "stage5_report.md"
