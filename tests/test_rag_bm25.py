"""BM25: keyword search with no neural model (decision D27).

A chunk scores higher for a question when it contains the question's words, more so
when a word is rare in the collection, less so when the chunk is long. Standard
settings, never tuned: k1 = 1.2, b = 0.75.
"""

import math

import pytest

from rag.bm25 import BM25Index, bm25_terms
from tests.rag_toy import make_chunk

CHUNKS = (
    make_chunk("c#1", "cat sat mat"),
    make_chunk("c#2", "cat cat dog"),
    make_chunk("c#3", "bird flew far away home"),
)
K1, B = 1.2, 0.75


def expected_score(tf, doc_length, df, n=3, average_length=11 / 3):
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    return idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * doc_length / average_length))


def test_words_are_lower_cased_and_punctuation_is_dropped():
    assert bm25_terms("The Corvan Bridge, 212 metres!") == ["the", "corvan", "bridge", "212", "metres"]
    assert bm25_terms("1,243 metres") == ["1243", "metres"]


def test_scores_follow_the_bm25_formula():
    scores = BM25Index(CHUNKS).scores("cat")
    assert scores[0] == pytest.approx(expected_score(tf=1, doc_length=3, df=2))
    assert scores[1] == pytest.approx(expected_score(tf=2, doc_length=3, df=2))
    assert scores[2] == 0.0


def test_the_score_of_a_question_is_the_sum_over_its_words():
    index = BM25Index(CHUNKS)
    both = index.scores("cat dog")
    assert both[1] == pytest.approx(index.scores("cat")[1] + index.scores("dog")[1])


def test_a_word_repeated_in_the_question_counts_once():
    index = BM25Index(CHUNKS)
    assert list(index.scores("cat cat cat")) == pytest.approx(list(index.scores("cat")))


def test_a_rare_word_counts_for_more_than_a_common_one():
    index = BM25Index(CHUNKS)
    assert index.scores("dog")[1] > index.scores("cat")[0]  # "dog" is in one chunk, "cat" in two


def test_more_occurrences_help_but_less_each_time():
    chunks = (make_chunk("a", "cat x x x"), make_chunk("b", "cat cat x x"), make_chunk("c", "cat cat cat x"), make_chunk("d", "y y y y"))
    one, two, three, _ = BM25Index(chunks).scores("cat")
    assert one < two < three
    assert (two - one) > (three - two)


def test_the_same_word_count_scores_lower_in_a_longer_chunk():
    chunks = (make_chunk("short", "cat x"), make_chunk("long", "cat x x x x x x x"), make_chunk("other", "y y"))
    short, long, _ = BM25Index(chunks).scores("cat")
    assert short > long


def test_a_word_that_is_in_no_chunk_changes_nothing():
    index = BM25Index(CHUNKS)
    assert list(index.scores("cat zebra")) == pytest.approx(list(index.scores("cat")))
    assert not index.scores("zebra").any()


def test_search_returns_every_chunk_best_first():
    hits = BM25Index(CHUNKS).search("cat dog")
    assert [hit.chunk.id for hit in hits] == ["c#2", "c#1", "c#3"]
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].score > hits[1].score > hits[2].score == 0.0


def test_equal_scores_keep_the_order_of_the_chunks():
    chunks = (make_chunk("a", "same words"), make_chunk("b", "same words"), make_chunk("c", "same words"))
    assert [hit.chunk.id for hit in BM25Index(chunks).search("same")] == ["a", "b", "c"]
    assert [hit.chunk.id for hit in BM25Index(chunks).search("nothing matches")] == ["a", "b", "c"]


def test_matching_ignores_case():
    hits = BM25Index((make_chunk("a", "The Rhine River"), make_chunk("b", "A mountain"))).search("rhine")
    assert hits[0].chunk.id == "a" and hits[0].score > 0


def test_the_settings_can_be_read_back():
    index = BM25Index(CHUNKS)
    assert (index.k1, index.b) == (1.2, 0.75)


def test_an_index_needs_at_least_one_chunk():
    with pytest.raises(ValueError):
        BM25Index(())
