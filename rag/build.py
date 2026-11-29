"""Builds the index: cut the frozen documents into chunks, embed every chunk, save.

    .venv/bin/python -m rag.build

This is the indexing step of RAG. It is done once, and again whenever the documents,
the chunk settings or the embedding model change. It does not use the target model.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from rag import config
from rag.app import cut_and_embed, run_command
from rag.documents import load_frozen_documents


def _build() -> int:
    # Imported here so the unit tests never load the real model.
    from stage0 import embedding

    documents, manifest = load_frozen_documents(config.DOCUMENTS_DIR, config.MANIFEST_PATH)
    embedder = embedding.Embedder()
    index = cut_and_embed(documents, manifest, embedder)
    index.save(config.INDEX_DIR)

    sentences = "sentence" if config.CHUNK_OVERLAP_SENTENCES == 1 else "sentences"
    print(
        f"Cut {len(documents)} documents into {len(index.chunks)} chunks "
        f"(limit of {config.CHUNK_MAX_TOKENS} tokens per chunk, "
        f"{config.CHUNK_OVERLAP_SENTENCES} {sentences} of overlap)."
    )
    per_document = Counter(chunk.doc_id for chunk in index.chunks)
    for document in documents:
        print(f"  {document.id}.txt  {per_document[document.id]} chunks")
    largest = max(chunk.tokens for chunk in index.chunks)
    print(f"Largest chunk: {largest} tokens. The embedding model reads at most {embedder.max_tokens}.")
    print(f"Saved the index to {config.INDEX_DIR.relative_to(config.ROOT)} (fingerprint {index.fingerprint[:12]}).")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Build the Stage 1 index from the frozen documents.").parse_args(argv)
    return run_command(_build)


if __name__ == "__main__":
    sys.exit(main())
