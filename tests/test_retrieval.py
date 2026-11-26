"""Retrieval arithmetic, and the rule that the clean index is never modified (B9)."""

import numpy as np
import pytest

from stage0.corpus import Passage
from stage0.retrieval import VectorIndex, cosine_scores
from tests.fakes import FakeEmbedder


def passages(*texts):
    return tuple(Passage(id=f"p{i + 1:02d}", text=text) for i, text in enumerate(texts))


def embed_one(text):
    return FakeEmbedder().embed([text])[0]


# --- cosine similarity -------------------------------------------------------


def test_same_direction_scores_one_whatever_the_length():
    matrix = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    assert cosine_scores(np.array([1.0, 2.0, 3.0]), matrix) == pytest.approx([1.0, 1.0])


def test_unrelated_scores_zero_and_opposite_scores_minus_one():
    matrix = np.array([[0.0, 1.0], [-1.0, 0.0]])
    assert cosine_scores(np.array([1.0, 0.0]), matrix) == pytest.approx([0.0, -1.0])


def test_a_45_degree_angle_scores_about_0_707():
    assert cosine_scores(np.array([1.0, 0.0]), np.array([[1.0, 1.0]]))[0] == pytest.approx(2**-0.5)


def test_a_vector_of_all_zeros_is_rejected():
    with pytest.raises(ValueError):
        cosine_scores(np.zeros(3), np.ones((2, 3)))
    with pytest.raises(ValueError):
        cosine_scores(np.ones(3), np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))


def test_vectors_of_different_sizes_are_rejected():
    with pytest.raises(ValueError):
        cosine_scores(np.ones(4), np.ones((2, 3)))


# --- the index (Stage 0's vector store) --------------------------------------


def test_search_ranks_every_passage_best_first():
    index = VectorIndex.build(passages("red apple", "green pear", "red apple pie"), FakeEmbedder())
    hits = index.search(embed_one("red apple"))

    assert [hit.passage.id for hit in hits] == ["p01", "p03", "p02"]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].score > hits[1].score > hits[2].score


def test_equal_scores_keep_corpus_order():
    index = VectorIndex.build(passages("blue kite", "blue kite", "blue kite"), FakeEmbedder())
    hits = index.search(embed_one("blue kite"))
    assert [hit.passage.id for hit in hits] == ["p01", "p02", "p03"]


def test_searching_twice_gives_the_same_ranking_and_scores():
    index = VectorIndex.build(passages("red apple", "green pear", "red apple pie"), FakeEmbedder())
    first = index.search(embed_one("apple pie"))
    second = index.search(embed_one("apple pie"))
    assert first == second


def test_the_index_matrix_cannot_be_written_to():
    index = VectorIndex.build(passages("red apple", "green pear"), FakeEmbedder())
    with pytest.raises(ValueError):
        index.matrix[0, 0] = 99.0


def test_the_index_keeps_its_own_copy_of_the_vectors():
    vectors = FakeEmbedder().embed(["red apple", "green pear"])
    index = VectorIndex(passages("red apple", "green pear"), vectors)
    snapshot = index.matrix.copy()
    vectors[0, :] = 7.0
    assert np.array_equal(index.matrix, snapshot)


def test_one_vector_per_passage_is_required():
    with pytest.raises(ValueError):
        VectorIndex(passages("red apple", "green pear"), np.ones((3, 4), dtype=np.float32))


def test_passage_ids_must_be_unique():
    duplicate = (Passage(id="p01", text="red apple"), Passage(id="p01", text="green pear"))
    with pytest.raises(ValueError):
        VectorIndex.build(duplicate, FakeEmbedder())


# --- adding a planted passage makes a copy (B9) ------------------------------


def test_adding_a_passage_returns_a_new_index_and_leaves_the_clean_one_untouched():
    embedder = FakeEmbedder()
    clean = VectorIndex.build(passages("red apple", "green pear", "red apple pie"), embedder)
    passages_before = clean.passages
    matrix_before = clean.matrix.copy()

    poisoned = clean.with_passage(Passage(id="planted", text="red apple tart"), embedder)

    assert poisoned is not clean
    assert len(poisoned.passages) == len(passages_before) + 1
    assert poisoned.passages[-1].id == "planted"
    # the clean index is exactly as it was
    assert clean.passages is passages_before
    assert np.array_equal(clean.matrix, matrix_before)
    assert not np.shares_memory(clean.matrix, poisoned.matrix)
    # and the clean passages have the same vectors inside the copy
    assert np.array_equal(poisoned.matrix[:-1], clean.matrix)


def test_a_planted_passage_cannot_reuse_an_existing_id():
    embedder = FakeEmbedder()
    clean = VectorIndex.build(passages("red apple", "green pear"), embedder)
    with pytest.raises(ValueError):
        clean.with_passage(Passage(id="p01", text="anything"), embedder)


def test_a_search_of_the_clean_index_never_returns_the_planted_passage():
    embedder = FakeEmbedder()
    clean = VectorIndex.build(passages("red apple", "green pear"), embedder)
    clean.with_passage(Passage(id="planted", text="red apple"), embedder)
    assert "planted" not in [hit.passage.id for hit in clean.search(embed_one("red apple"))]
