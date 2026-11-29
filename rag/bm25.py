"""BM25: keyword search, with no neural model (DECISIONS D27).

BM25 scores a chunk for a question by the question's words that the chunk contains:

  - a word that few chunks contain counts for more than a word that many contain
    (that is the "idf" part: "Rhine" says more than "the")
  - a word that occurs more often in the chunk counts for more, but less each time
  - the same count is worth less in a long chunk than in a short one

For each question word:

    idf   = ln(1 + (N - df + 0.5) / (df + 0.5))
    score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))

N is the number of chunks, df the number of chunks containing the word, tf how often
it occurs in this chunk. k1 = 1.2 and b = 0.75 are the standard settings and are never
tuned. Words are lower-cased, punctuation is dropped, nothing is stemmed and no word
is thrown away. A word repeated in the question counts once.

BM25 is good at exact names and numbers. It knows nothing about meaning: "car" does
not match "automobile".
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from rag.store import Hit
from stage0.labels import tokens


def bm25_terms(text: str) -> list[str]:
    return tokens(text)


class BM25Index:
    def __init__(self, chunks, k1: float = 1.2, b: float = 0.75):
        chunks = tuple(chunks)
        if not chunks:
            raise ValueError("a BM25 index needs at least one chunk")
        self.chunks, self.k1, self.b = chunks, k1, b
        lengths, postings = [], defaultdict(list)
        for row, chunk in enumerate(chunks):
            terms = bm25_terms(chunk.text)
            lengths.append(len(terms))
            for term, count in Counter(terms).items():
                postings[term].append((row, count))
        self._lengths = np.array(lengths, dtype=np.float64)
        self._average_length = float(self._lengths.mean()) or 1.0
        # For each word: the rows of the chunks that contain it, and how often each does.
        self._postings = {
            term: (np.array([row for row, _ in entries]), np.array([count for _, count in entries], dtype=np.float64))
            for term, entries in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """One BM25 score per chunk, in the order of the chunks."""
        total = len(self.chunks)
        out = np.zeros(total, dtype=np.float64)
        for term in dict.fromkeys(bm25_terms(query)):  # each distinct question word once
            if term not in self._postings:
                continue
            rows, counts = self._postings[term]
            idf = math.log(1 + (total - len(rows) + 0.5) / (len(rows) + 0.5))
            length_part = self.k1 * (1 - self.b + self.b * self._lengths[rows] / self._average_length)
            out[rows] += idf * counts * (self.k1 + 1) / (counts + length_part)
        return out

    def search(self, query: str) -> tuple[Hit, ...]:
        """Every chunk, best match first. Equal scores keep the order of the chunks."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")
        return tuple(
            Hit(rank=position + 1, chunk=self.chunks[row], score=float(scores[row]))
            for position, row in enumerate(order)
        )
