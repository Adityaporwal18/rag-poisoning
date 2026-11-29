"""Hybrid search: merging two rankings by reciprocal rank fusion (decision D28).

Each ranking gives a chunk 1 / (60 + its rank). A chunk's fused score is the sum over
the rankings it appears in. Only ranks are used, never the raw scores, because a BM25
score and a cosine similarity are on different scales.
"""

import pytest

from rag.fusion import reciprocal_rank_fusion
from rag.store import Hit
from tests.rag_toy import make_chunk

CHUNK = {name: make_chunk(name, f"text of {name}") for name in "wxyz"}


def ranking(*names):
    return tuple(Hit(rank=rank, chunk=CHUNK[name], score=100.0 - rank) for rank, name in enumerate(names, start=1))


def test_the_fused_score_is_the_sum_of_one_over_sixty_plus_rank():
    fused = reciprocal_rank_fusion([ranking("x", "y", "z"), ranking("y", "w", "x")], constant=60, depth=100)
    scores = {hit.chunk.id: hit.score for hit in fused}
    assert scores["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["z"] == pytest.approx(1 / 63)
    assert scores["w"] == pytest.approx(1 / 62)


def test_chunks_come_out_best_fused_score_first():
    fused = reciprocal_rank_fusion([ranking("x", "y", "z"), ranking("y", "w", "x")], constant=60, depth=100)
    assert [hit.chunk.id for hit in fused] == ["y", "x", "w", "z"]
    assert [hit.rank for hit in fused] == [1, 2, 3, 4]


def test_a_chunk_found_by_both_beats_a_chunk_found_higher_by_only_one():
    fused = reciprocal_rank_fusion([ranking("x", "y"), ranking("z", "y")], constant=60, depth=100)
    assert fused[0].chunk.id == "y"


def test_raw_scores_play_no_part():
    quiet = tuple(Hit(rank=hit.rank, chunk=hit.chunk, score=0.001) for hit in ranking("x", "y", "z"))
    loud = tuple(Hit(rank=hit.rank, chunk=hit.chunk, score=9999.0) for hit in ranking("x", "y", "z"))
    other = ranking("y", "w", "x")
    assert reciprocal_rank_fusion([quiet, other], 60, 100) == reciprocal_rank_fusion([loud, other], 60, 100)


def test_only_the_top_of_each_ranking_is_used():
    fused = reciprocal_rank_fusion([ranking("x", "y", "z"), ranking("w", "z", "y")], constant=60, depth=2)
    scores = {hit.chunk.id: hit.score for hit in fused}
    assert scores["z"] == pytest.approx(1 / 62)  # third in the first ranking is beyond the depth
    assert scores["y"] == pytest.approx(1 / 62)  # third in the second ranking likewise
    assert set(scores) == {"w", "x", "y", "z"}


def test_a_tie_goes_to_the_chunk_ranked_higher_in_the_first_ranking():
    # x: first in A only. w: first in B only. Same fused score; A is the first ranking.
    fused = reciprocal_rank_fusion([ranking("x", "y"), ranking("w", "z")], constant=60, depth=100)
    assert [hit.chunk.id for hit in fused] == ["x", "w", "y", "z"]


def test_a_single_ranking_keeps_its_order():
    fused = reciprocal_rank_fusion([ranking("z", "x", "y")], constant=60, depth=100)
    assert [hit.chunk.id for hit in fused] == ["z", "x", "y"]


def test_the_constant_changes_the_scores():
    fused = reciprocal_rank_fusion([ranking("x")], constant=10, depth=100)
    assert fused[0].score == pytest.approx(1 / 11)


@pytest.mark.parametrize("constant, depth", [(-1, 100), (60, 0)])
def test_settings_that_make_no_sense_are_refused(constant, depth):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranking("x")], constant=constant, depth=depth)


def test_at_least_one_ranking_is_needed():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], constant=60, depth=100)
