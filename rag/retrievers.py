"""The ways of searching that Stage 2 compares (DECISIONS D27, D28, D29).

Every retriever takes a question and returns a ranking of chunks, best first:

  dense     embedding search: the question's vector against every chunk's vector.
            It matches meaning.
  bm25      keyword search. It matches exact words.
  hybrid    the two rankings merged by reciprocal rank fusion.
  +rerank   any of them, with the top few reordered by the reranker.

Some embedding models are meant to be given a fixed piece of text in front of a
question, and only a question (the "query prefix"). The dense retriever adds it. It is
never added to a chunk.
"""

from __future__ import annotations

from rag.fusion import reciprocal_rank_fusion
from rag.rerank import rerank
from rag.store import ChunkIndex, Hit


class DenseRetriever:
    name = "dense"

    def __init__(self, index: ChunkIndex, embedder, query_prefix: str = ""):
        self.index, self.embedder, self.query_prefix = index, embedder, query_prefix

    def search(self, question: str) -> tuple[Hit, ...]:
        return self.index.search(self.embedder.embed([self.query_prefix + question])[0])


class BM25Retriever:
    name = "bm25"

    def __init__(self, bm25):
        self.bm25 = bm25

    def search(self, question: str) -> tuple[Hit, ...]:
        return self.bm25.search(question)


class HybridRetriever:
    name = "hybrid"

    def __init__(self, dense, bm25, constant: int, depth: int):
        self.dense, self.bm25, self.constant, self.depth = dense, bm25, constant, depth

    def search(self, question: str) -> tuple[Hit, ...]:
        # The dense ranking is given first, so a tie in the fused score goes to it.
        return reciprocal_rank_fusion(
            [self.dense.search(question), self.bm25.search(question)], self.constant, self.depth
        )


class RerankedRetriever:
    def __init__(self, inner, scorer, top_n: int):
        self.inner, self.scorer, self.top_n = inner, scorer, top_n
        self.name = f"{inner.name}+rerank"

    def search(self, question: str) -> tuple[Hit, ...]:
        return rerank(question, self.inner.search(question), self.scorer, self.top_n)
