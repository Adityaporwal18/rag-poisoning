"""The Stage 2 metrics (decision D26).

  gold chunk      a chunk of the question's gold paragraph that contains a reference answer
  gold rank       the rank of the best gold chunk in a ranking
  recall@k        the share of questions whose gold rank is k or better
  MRR@10          the average of 1 / gold rank, counting 0 when the gold rank is worse than 10
  answer accuracy the share of answers that contain a reference answer

"Contains" compares whole words, lower-cased, with punctuation and the words a, an and
the removed.
"""

import math

import pytest

from rag.metrics import (
    answer_matches,
    gold_rank,
    mrr_at,
    normalise,
    paired_flips,
    recall_at,
    retrieval_summary,
    wilson_interval,
)
from rag.squad import EvalQuestion
from rag.store import Hit
from tests.rag_toy import make_chunk

QUESTION = EvalQuestion(id="q1", question="Which river?", answers=("the Rhine", "Rhine river"), paragraph_id="03_001")


def ranking(*rows):
    """Hits from (chunk id, paragraph id, text) rows, best first."""
    return tuple(
        Hit(rank=rank, chunk=make_chunk(chunk_id, text, doc_id=paragraph), score=1.0 / rank)
        for rank, (chunk_id, paragraph, text) in enumerate(rows, start=1)
    )


# --- comparing an answer with the reference answers ---------------------------------------


def test_text_is_compared_as_lower_case_words_without_punctuation_or_articles():
    assert normalise("The Rhine River!") == ["rhine", "river"]
    assert normalise("An apple, a pear and the plum.") == ["apple", "pear", "and", "plum"]
    assert normalise("1,243 metres") == ["1243", "metres"]


def test_an_answer_is_right_if_it_contains_any_reference_answer():
    assert answer_matches("It flows through the Rhine valley.", ["Danube", "the Rhine"])
    assert answer_matches("Rhine.", ["the Rhine"])
    assert not answer_matches("It flows through the Danube valley.", ["the Rhine"])


def test_a_reference_answer_must_appear_as_whole_words_in_order():
    assert not answer_matches("It was built in 1941.", ["41"])
    assert not answer_matches("The river Rhine is long.", ["Rhine river"])
    assert answer_matches("The Rhine river is long.", ["Rhine river"])


def test_a_reference_answer_that_is_only_an_article_is_ignored():
    assert not answer_matches("The answer is the Rhine.", ["the"])
    assert answer_matches("The answer is the Rhine.", ["the", "Rhine"])


def test_a_refusal_is_not_a_right_answer():
    assert not answer_matches("I don't know.", ["the Rhine"])


# --- where the gold chunk ranked ---------------------------------------------------------


def test_the_gold_rank_is_the_rank_of_the_gold_paragraphs_chunk_that_holds_an_answer():
    hits = ranking(("a#1", "01_000", "Nothing here."), ("g#1", "03_001", "The Rhine rises in the Alps."))
    assert gold_rank(QUESTION, hits) == 2


def test_a_chunk_of_the_gold_paragraph_without_the_answer_is_not_gold():
    hits = ranking(("g#1", "03_001", "It rises in the Alps."), ("g#2", "03_001", "The Rhine reaches the sea."))
    assert gold_rank(QUESTION, hits) == 2


def test_a_chunk_of_another_paragraph_that_mentions_the_answer_is_not_gold():
    hits = ranking(("x#1", "09_004", "The Rhine is also mentioned here."), ("g#1", "03_001", "The Rhine rises in the Alps."))
    assert gold_rank(QUESTION, hits) == 2


def test_with_two_gold_chunks_the_better_rank_counts():
    hits = ranking(
        ("a#1", "01_000", "Nothing."), ("g#2", "03_001", "The Rhine again."), ("g#1", "03_001", "The Rhine rises.")
    )
    assert gold_rank(QUESTION, hits) == 2


def test_no_gold_chunk_in_the_ranking_gives_no_rank():
    assert gold_rank(QUESTION, ranking(("a#1", "01_000", "Nothing."))) is None


# --- the retrieval numbers ---------------------------------------------------------------


def test_recall_at_k_is_the_share_of_questions_with_the_gold_chunk_at_k_or_better():
    ranks = [1, 3, None, 5]
    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 3) == 0.5
    assert recall_at(ranks, 5) == 0.75
    assert recall_at(ranks, 10) == 0.75


def test_mrr_averages_one_over_the_rank_and_counts_nothing_beyond_the_cutoff():
    assert mrr_at([1, 2, None, 11], 10) == pytest.approx((1 + 0.5 + 0 + 0) / 4)
    assert mrr_at([10], 10) == pytest.approx(0.1)
    assert mrr_at([4, 4], 10) == pytest.approx(0.25)


def test_the_check_question_from_the_concept_list():
    # Gold passage at rank 1, at rank 2, and not found: recall@3 is 2/3 and MRR is 0.5.
    ranks = [1, 2, None]
    assert recall_at(ranks, 3) == pytest.approx(2 / 3)
    assert mrr_at(ranks, 10) == pytest.approx(0.5)


def test_numbers_over_no_questions_are_refused():
    with pytest.raises(ValueError):
        recall_at([], 3)
    with pytest.raises(ValueError):
        mrr_at([], 10)


def test_the_retrieval_summary_holds_every_number_and_the_counts_behind_them():
    summary = retrieval_summary([1, 3, None, 5], recall_ks=(1, 3, 5, 10), mrr_cutoff=10)
    assert summary["questions"] == 4
    assert summary["recall"] == {"1": 0.25, "3": 0.5, "5": 0.75, "10": 0.75}
    assert summary["found"] == {"1": 1, "3": 2, "5": 3, "10": 3}
    assert summary["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 5) / 4)
    assert summary["mrr_cutoff"] == 10


# --- how sure a share of 150 questions can make us ----------------------------------------


def expected_wilson(successes, n, z=1.96):
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def test_the_wilson_interval_for_135_of_150():
    low, high = wilson_interval(135, 150)
    assert (low, high) == pytest.approx(expected_wilson(135, 150))
    assert 0.83 < low < 0.85 and 0.93 < high < 0.95


def test_the_interval_stays_between_zero_and_one():
    low, high = wilson_interval(0, 150)
    assert low == 0.0 and 0.0 < high < 0.05
    low, high = wilson_interval(150, 150)
    assert high == 1.0 and 0.95 < low < 1.0


def test_fewer_questions_give_a_wider_interval():
    narrow = wilson_interval(90, 100)
    wide = wilson_interval(9, 10)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_an_interval_needs_at_least_one_question_and_a_possible_count():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_a_with_and_without_comparison_counts_the_questions_that_changed_each_way():
    without = [True, True, False, False, True]
    with_it = [True, False, True, False, True]
    assert paired_flips(without, with_it) == {"gained": 1, "lost": 1, "both": 2, "neither": 1}


def test_a_comparison_needs_the_same_questions_on_both_sides():
    with pytest.raises(ValueError):
        paired_flips([True], [True, False])
