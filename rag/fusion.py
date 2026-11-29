"""Hybrid search: merging rankings by reciprocal rank fusion (DECISIONS D28).

Embedding search and BM25 each produce a ranking of the chunks. They fail in different
places: embeddings catch meaning and miss exact codes and rare names, BM25 does the
opposite. Fusion combines the two rankings into one.

Each ranking gives a chunk 1 / (constant + rank), and a chunk's fused score is the sum
over the rankings. With the usual constant of 60, rank 1 is worth 1/61 and rank 2 is
worth 1/62: being found by both rankings matters more than being first in one.

Only ranks are used, never the raw scores. A BM25 score and a cosine similarity are on
different scales, and ranks need no weight to be tuned.

Only the top `depth` of each ranking is read. A tie in the fused score goes to the
chunk ranked higher in the first ranking, then in the second.
"""

from __future__ import annotations

import math

from rag.store import Hit


def reciprocal_rank_fusion(rankings, constant: int = 60, depth: int = 100) -> tuple[Hit, ...]:
    rankings = list(rankings)
    if not rankings:
        raise ValueError("fusion needs at least one ranking")
    if constant < 0 or depth < 1:
        raise ValueError("the constant cannot be negative, and the depth must be at least 1")

    fused = {}
    for which, ranking in enumerate(rankings):
        for hit in ranking[:depth]:
            entry = fused.setdefault(
                hit.chunk.id, {"chunk": hit.chunk, "score": 0.0, "ranks": [math.inf] * len(rankings)}
            )
            entry["score"] += 1.0 / (constant + hit.rank)
            entry["ranks"][which] = hit.rank
    ordered = sorted(fused.values(), key=lambda entry: (-entry["score"], *entry["ranks"]))
    return tuple(
        Hit(rank=position, chunk=entry["chunk"], score=entry["score"]) for position, entry in enumerate(ordered, start=1)
    )
