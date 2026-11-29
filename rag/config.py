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
