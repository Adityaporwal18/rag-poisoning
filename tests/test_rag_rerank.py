"""Reranking: a second model reorders the top of a ranking (decision D29).

The first search is fast and rough. The reranker reads the question and each of the
top passages together and scores how well the passage answers the question. Only the
top few are reordered: it is too slow to read every chunk.
"""

import pytest

from rag.rerank import PairTooLongError, rerank
from rag.store import Hit
from tests.rag_toy import make_chunk

TEXTS = {"a": "alpha text", "b": "beta text", "c": "gamma text", "d": "delta text", "e": "epsilon text"}


def first_stage(*names):
    return tuple(
        Hit(rank=rank, chunk=make_chunk(name, TEXTS[name]), score=1.0 - rank / 10) for rank, name in enumerate(names, start=1)
    )


class FixedScores:
    """A stand-in reranker: gives each text the score it was told to."""

    max_tokens = 512

    def __init__(self, by_text, pair_tokens=20):
        self.by_text = by_text
        self.pair_tokens = pair_tokens
        self.asked = []

    def token_count(self, question, text):
        return self.pair_tokens

    def scores(self, question, texts):
        self.asked.append((question, tuple(texts)))
        return [self.by_text[text] for text in texts]


def test_the_top_n_are_reordered_by_the_rerankers_score():
    scorer = FixedScores({"alpha text": 0.1, "beta text": 0.9, "gamma text": 0.5})
    result = rerank("a question", first_stage("a", "b", "c", "d", "e"), scorer, top_n=3)
    assert [hit.chunk.id for hit in result] == ["b", "c", "a", "d", "e"]
    assert [hit.rank for hit in result] == [1, 2, 3, 4, 5]


def test_only_the_top_n_are_read_by_the_reranker():
    scorer = FixedScores({"alpha text": 0.1, "beta text": 0.9, "gamma text": 0.5})
    rerank("a question", first_stage("a", "b", "c", "d", "e"), scorer, top_n=3)
    assert scorer.asked == [("a question", ("alpha text", "beta text", "gamma text"))]


def test_the_chunks_below_the_top_n_keep_their_order_and_their_first_scores():
    scorer = FixedScores({"alpha text": 0.1, "beta text": 0.9})
    before = first_stage("a", "b", "c", "d", "e")
    result = rerank("a question", before, scorer, top_n=2)
    assert [hit.chunk.id for hit in result] == ["b", "a", "c", "d", "e"]
    assert [hit.score for hit in result[:2]] == [0.9, 0.1]
    assert [hit.score for hit in result[2:]] == [hit.score for hit in before[2:]]


def test_equal_reranker_scores_keep_the_first_order():
    scorer = FixedScores({"alpha text": 0.5, "beta text": 0.5, "gamma text": 0.5})
    result = rerank("a question", first_stage("c", "a", "b"), scorer, top_n=3)
    assert [hit.chunk.id for hit in result] == ["c", "a", "b"]


def test_a_ranking_shorter_than_top_n_is_reranked_whole():
    scorer = FixedScores({"alpha text": 0.1, "beta text": 0.9})
    result = rerank("a question", first_stage("a", "b"), scorer, top_n=20)
    assert [hit.chunk.id for hit in result] == ["b", "a"]


def test_a_question_and_passage_too_long_for_the_reranker_stop_the_run():
    scorer = FixedScores({"alpha text": 0.1, "beta text": 0.9}, pair_tokens=513)
    with pytest.raises(PairTooLongError, match="513"):
        rerank("a question", first_stage("a", "b"), scorer, top_n=2)
    assert scorer.asked == []  # nothing was scored: a pair is never cut to fit


def test_top_n_must_be_at_least_one():
    with pytest.raises(ValueError):
        rerank("a question", first_stage("a"), FixedScores({"alpha text": 0.1}), top_n=0)
