"""What the Stage 2 commands share: the frozen evaluation set, the collection, the indexes.

The order of work in Stage 2 is enforced here and in the commands:

    1. the evaluation set is drawn by rule and frozen            (rag.draw_evalset)
    2. the embedding model is chosen on the development questions (rag.compare_embeddings)
    3. the set-ups are measured                                   (rag.baseline)

The collection is cut into chunks once, with the tokenizer of the embedding model used
in Stages 0 and 1, so every embedding model that is compared sees exactly the same chunks.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from rag import config
from rag.app import NotReadyError
from rag.chunking import chunk_documents
from rag.evalset import collection_documents, load_eval_set
from rag.squad import load_squad
from rag.store import ChunkIndex, IndexMissingError, StaleIndexError, index_fingerprint
from stage0.corpus import DataNotFrozenError, assert_frozen


def recorded_or_rerun(path: Path, now: datetime) -> Path:
    """The first run is the recorded one. A later run is saved beside it, never over it."""
    path = Path(path)
    if not path.exists():
        return path
    return path.with_name(f"{path.stem}_rerun_{now:%Y%m%d-%H%M%S}{path.suffix}")


def load_frozen_eval_set():
    """The only way a Stage 2 command loads its data: the freeze is checked first."""
    if not config.EVALSET_PATH.exists():
        raise NotReadyError(
            "The evaluation set has not been drawn, so it is not frozen either. "
            "Draw it with: .venv/bin/python -m rag.draw_evalset"
        )
    if not config.EVALSET_MANIFEST_PATH.exists():
        raise DataNotFrozenError(
            "The Stage 2 evaluation set is not frozen yet. Freeze it with: "
            '.venv/bin/python -m rag.draw_evalset --freeze --approved-by "<name>"'
        )
    manifest = assert_frozen(config.EVALSET_MANIFEST_PATH, [config.SQUAD_PATH, config.EVALSET_PATH])
    paragraphs, _ = load_squad(config.SQUAD_PATH)
    eval_set = load_eval_set(config.EVALSET_PATH)
    drawn_with = (eval_set.details["chunk_max_tokens"], eval_set.details["chunk_overlap_sentences"])
    if drawn_with != (config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES):
        raise NotReadyError(
            f"The evaluation set was drawn with a chunk limit and overlap of {drawn_with}, and the settings "
            f"are now {(config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES)}. The two must agree."
        )
    return paragraphs, eval_set, manifest


def open_embedder(key: str):
    """Load one of the pinned embedding models of D30."""
    # Imported here so the unit tests never load a real model.
    from stage0 import embedding

    candidate = config.EMBEDDING_CANDIDATES[key]
    return embedding.Embedder(model_name=candidate["model"], revision=candidate["revision"])


def collection_chunks(paragraphs, eval_set, count_tokens):
    """The collection that is searched, and its chunks."""
    documents = collection_documents(paragraphs, eval_set.excluded_paragraph_ids)
    chunks = chunk_documents(documents, count_tokens, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES)
    return documents, chunks


def open_index(key: str, chunks, embedder, manifest: dict) -> ChunkIndex:
    """The saved index for one embedding model, built first if it is missing or out of date."""
    fingerprint = index_fingerprint(
        document_hashes=manifest["sha256"],
        max_tokens=config.CHUNK_MAX_TOKENS,
        overlap_sentences=config.CHUNK_OVERLAP_SENTENCES,
        embedding_model=config.EMBEDDING_CANDIDATES[key]["model"],
        embedding_revision=embedder.revision,
        chunker_version=config.CHUNKER_VERSION,
    )
    folder = config.STAGE2_INDEX_DIR / key
    try:
        index = ChunkIndex.load(folder, fingerprint)
        if index.chunks == tuple(chunks):
            return index
    except (IndexMissingError, StaleIndexError):
        pass
    index = ChunkIndex.build(chunks, embedder, fingerprint)
    index.save(folder)
    print(f"Built the index for {key}: {len(index.chunks)} chunks.", flush=True)
    return index


def read_embedding_decision() -> dict:
    if not config.DEV_EMBEDDINGS_PATH.exists():
        raise NotReadyError(
            "The embedding model has not been chosen yet (decision D30). "
            "Run: .venv/bin/python -m rag.compare_embeddings"
        )
    return json.loads(config.DEV_EMBEDDINGS_PATH.read_text(encoding="utf-8"))


def relative(path) -> str:
    return str(Path(path).relative_to(config.ROOT))
