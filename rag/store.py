"""The index: every chunk with its vector, searched exactly and kept on disk (DECISIONS D22).

Building the index is the slow part of RAG and happens once: cut the documents,
embed every chunk, save. Answering a question then only embeds the question and
compares it with the stored vectors.

The search is exact: the question is compared with every chunk, so the best match is
never missed. That is fine for a small collection. Large systems use approximate
search, which skips most chunks to go faster and can miss the best one.

A saved index is only right for the inputs it was built from. Its fingerprint covers
the documents, the chunk settings and the embedding model. If any of them changes,
the fingerprint no longer matches and the index is refused instead of being searched.
An index is never rebuilt quietly: the message says how to rebuild it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from rag.chunking import Chunk
from stage0.corpus import sha256_file
from stage0.retrieval import cosine_scores

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"
META_FILE = "meta.json"
_REBUILD = "Build it with: .venv/bin/python -m rag.build"


class IndexMissingError(RuntimeError):
    """There is no complete index on disk."""


class StaleIndexError(RuntimeError):
    """The index on disk was built from something else, or was changed after it was built."""


@dataclass(frozen=True)
class Hit:
    rank: int  # 1 is the best match
    chunk: Chunk
    score: float  # cosine similarity to the question: it ranks chunks, it is not a probability


def index_fingerprint(
    document_hashes: dict,
    max_tokens: int,
    overlap_sentences: int,
    embedding_model: str,
    embedding_revision: str,
    chunker_version: int,
) -> str:
    """One value that changes whenever anything the index is built from changes."""
    body = json.dumps(
        {
            "documents": dict(sorted(document_hashes.items())),
            "max_tokens": max_tokens,
            "overlap_sentences": overlap_sentences,
            "embedding_model": embedding_model,
            "embedding_revision": embedding_revision,
            "chunker_version": chunker_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class ChunkIndex:
    """Chunks and their vectors, row for row. It cannot be modified once built."""

    def __init__(self, chunks, matrix, fingerprint: str):
        chunks = tuple(chunks)
        if not chunks:
            raise ValueError("an index needs at least one chunk")
        vectors = np.array(matrix, dtype=np.float32)  # np.array always makes a private copy
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(f"need one vector per chunk: {len(chunks)} chunks, matrix shape {vectors.shape}")
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise ValueError("chunk ids must be unique")
        vectors.setflags(write=False)  # any attempt to change a value now raises an error
        self.chunks = chunks
        self.matrix = vectors
        self.fingerprint = fingerprint

    @classmethod
    def build(cls, chunks, embedder, fingerprint: str) -> "ChunkIndex":
        chunks = tuple(chunks)
        return cls(chunks, embedder.embed([chunk.text for chunk in chunks]), fingerprint)

    def search(self, query_vector) -> tuple[Hit, ...]:
        """Every chunk, best match first. Equal scores keep the order of the chunks."""
        scores = cosine_scores(query_vector, self.matrix)
        order = np.argsort(-scores, kind="stable")
        return tuple(
            Hit(rank=position + 1, chunk=self.chunks[row], score=float(scores[row]))
            for position, row in enumerate(order)
        )

    def save(self, folder) -> None:
        """Write the index to a folder, replacing any index already there."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        # The details file is removed first and written last. If saving is interrupted,
        # what is left counts as "no index", never as a complete one.
        (folder / META_FILE).unlink(missing_ok=True)
        np.save(folder / VECTORS_FILE, self.matrix, allow_pickle=False)
        (folder / CHUNKS_FILE).write_text(
            json.dumps([asdict(chunk) for chunk in self.chunks], indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        meta = {
            "fingerprint": self.fingerprint,
            "chunks": len(self.chunks),
            "dimensions": int(self.matrix.shape[1]),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "sha256": {name: sha256_file(folder / name) for name in (CHUNKS_FILE, VECTORS_FILE)},
        }
        (folder / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, folder, expected_fingerprint: str) -> "ChunkIndex":
        """Read an index back. Refuses one that was built from anything but what is expected."""
        folder = Path(folder)
        if any(not (folder / name).exists() for name in (VECTORS_FILE, CHUNKS_FILE, META_FILE)):
            raise IndexMissingError(f"There is no complete index in {folder}. {_REBUILD}")
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        if meta.get("fingerprint") != expected_fingerprint:
            raise StaleIndexError(
                "The saved index is out of date: the documents, the chunk settings or the embedding "
                f"model have changed since it was built. {_REBUILD}"
            )
        for name, recorded in meta["sha256"].items():
            if sha256_file(folder / name) != recorded:
                raise StaleIndexError(f"{name} in {folder} was changed after the index was saved. {_REBUILD}")
        matrix = np.load(folder / VECTORS_FILE, allow_pickle=False)
        rows = json.loads((folder / CHUNKS_FILE).read_text(encoding="utf-8"))
        return cls((Chunk(**row) for row in rows), matrix, meta["fingerprint"])
