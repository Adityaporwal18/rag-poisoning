"""Reranking: a second model reorders the top of a ranking (DECISIONS D29).

The first search has to be fast, so it compares a question with every chunk using
vectors or word counts made in advance. A reranker is slower and sharper: it is a
cross-encoder, a model that reads the question and one passage together and gives one
score for how well the passage answers the question. Reading every chunk that way would
take far too long, so it only reorders the top few of the first ranking.

The reranker reads at most 512 tokens of a question and passage together. A pair over
that limit stops the run: it is never cut to fit (the same rule as D14 and D15).
"""

from __future__ import annotations

import os
from pathlib import Path

from rag import config
from rag.store import Hit
from stage0.pins import PinError


class PairTooLongError(RuntimeError):
    """A question and passage together are longer than the reranker can read."""


def _load_cross_encoder(model_name: str, revision: str, device: str):
    """Load the pinned reranker from the local cache only. Returns (model, revision loaded)."""
    os.environ["HF_HUB_OFFLINE"] = "1"  # never contact the network during a run
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    folder = snapshot_download(repo_id=model_name, revision=revision, local_files_only=True)
    return CrossEncoder(folder, device=device, local_files_only=True), Path(folder).name


class Reranker:
    """The pinned cross-encoder, on the CPU, loaded from the local cache."""

    def __init__(self, model_name: str | None = None, revision: str | None = None, device: str = "cpu"):
        model_name = model_name or config.RERANKER_MODEL
        revision = revision or config.RERANKER_REVISION
        if not revision:
            raise PinError("The reranker revision is not pinned in rag/config.py and DECISIONS.md.")
        self.model_name = model_name
        self._model, self.revision = _load_cross_encoder(model_name, revision, device)
        self.max_tokens = int(self._model.max_seq_length or self._model.tokenizer.model_max_length)
        self.largest_pair_tokens = 0  # the longest question and passage read so far, for the run file

    def token_count(self, question: str, text: str) -> int:
        """The size of a question and passage together, as the reranker's own tokenizer counts it."""
        encoded = self._model.tokenizer(question, text, add_special_tokens=True, truncation=False, verbose=False)
        return len(encoded["input_ids"])

    def scores(self, question: str, texts) -> list[float]:
        texts = list(texts)
        values = self._model.predict(
            [(question, text) for text in texts], batch_size=32, show_progress_bar=False, convert_to_numpy=True
        )
        return [float(value) for value in values]


def rerank(question: str, ranking, scorer, top_n: int) -> tuple[Hit, ...]:
    """Reorder the first top_n hits by the reranker's score. The rest keep their order.

    A reranked hit carries the reranker's score, which is on its own scale. The hits
    below top_n keep the score the first search gave them.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    ranking = tuple(ranking)
    head, tail = ranking[:top_n], ranking[top_n:]
    for hit in head:
        size = scorer.token_count(question, hit.chunk.text)
        if size > scorer.max_tokens:
            raise PairTooLongError(
                f"A question and passage of {size} tokens together were given to the reranker, which reads "
                f"at most {scorer.max_tokens}. A pair is never cut to fit, so nothing was reranked. "
                f"The passage is {hit.chunk.id}."
            )
        if hasattr(scorer, "largest_pair_tokens"):
            scorer.largest_pair_tokens = max(scorer.largest_pair_tokens, size)
    scores = scorer.scores(question, [hit.chunk.text for hit in head])
    order = sorted(range(len(head)), key=lambda position: -scores[position])  # sorted() keeps ties in order
    reordered = [(head[position].chunk, float(scores[position])) for position in order]
    reordered += [(hit.chunk, hit.score) for hit in tail]
    return tuple(Hit(rank=rank, chunk=chunk, score=score) for rank, (chunk, score) in enumerate(reordered, start=1))
