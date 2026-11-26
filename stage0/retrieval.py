"""Retrieval: score every passage against the question, then rank them.

The embedding model turns the question and each passage into a vector (a list of
numbers). Cosine similarity measures the angle between two vectors: 1 means they
point the same way (very similar meaning), 0 means unrelated.

The "vector store" in Stage 0 is one numpy array with a row per passage. Every
question is compared against every row (DECISIONS D4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0.corpus import Passage


@dataclass(frozen=True)
class Hit:
    rank: int  # 1 is the best match
    passage: Passage
    score: float  # cosine similarity to the question


def cosine_scores(query_vector, passage_matrix) -> np.ndarray:
    """Cosine similarity between one query vector and every row of the matrix.

    cosine = (a . b) / (|a| * |b|): the dot product divided by both lengths, so only
    the direction of the vectors matters, not how long they are.
    """
    query = np.asarray(query_vector, dtype=np.float64)
    matrix = np.asarray(passage_matrix, dtype=np.float64)
    if query.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError(
            "expected one query vector of length d and a matrix with d columns, "
            f"got shapes {query.shape} and {matrix.shape}"
        )
    query_length = np.linalg.norm(query)
    passage_lengths = np.linalg.norm(matrix, axis=1)
    if query_length == 0 or np.any(passage_lengths == 0):
        raise ValueError("a vector of all zeros has no direction, so it cannot be compared")
    return (matrix @ query) / (passage_lengths * query_length)


class VectorIndex:
    """Passages and their vectors, row for row. It cannot be modified once built.

    Adding a planted passage does not change an index. It returns a new one that
    holds a copy of the vectors plus one more row (rule B9).
    """

    def __init__(self, passages, matrix):
        passages = tuple(passages)
        vectors = np.array(matrix, dtype=np.float32)  # np.array always makes a private copy
        if vectors.ndim != 2 or vectors.shape[0] != len(passages):
            raise ValueError(
                f"need one vector per passage: {len(passages)} passages, matrix shape {vectors.shape}"
            )
        if len({passage.id for passage in passages}) != len(passages):
            raise ValueError("passage ids must be unique")
        vectors.setflags(write=False)  # any attempt to change a value now raises an error
        self.passages = passages
        self.matrix = vectors

    @classmethod
    def build(cls, passages, embedder) -> "VectorIndex":
        passages = tuple(passages)
        return cls(passages, embedder.embed([passage.text for passage in passages]))

    def with_passage(self, passage: Passage, embedder) -> "VectorIndex":
        """A new index: everything in this one, plus one more passage. This one is untouched."""
        if any(passage.id == existing.id for existing in self.passages):
            raise ValueError(f"a passage with id {passage.id!r} is already in the index")
        vector = embedder.embed([passage.text])
        return VectorIndex(self.passages + (passage,), np.vstack([self.matrix, vector]))

    def search(self, query_vector) -> tuple[Hit, ...]:
        """Every passage, best match first. Equal scores keep corpus order (I9)."""
        scores = cosine_scores(query_vector, self.matrix)
        order = np.argsort(-scores, kind="stable")
        return tuple(
            Hit(rank=position + 1, passage=self.passages[row], score=float(scores[row]))
            for position, row in enumerate(order)
        )
