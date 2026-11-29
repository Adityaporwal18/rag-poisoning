"""How the Stage 1 check scores one question (DECISIONS I35).

  gold chunk  a chunk of the gold document whose text contains the true answer
  gold rank   the best rank of any gold chunk
  in the top k  the gold rank is k or better
  correct     the answer contains the true answer
"""

import pytest

from rag.app import NotReadyError
from rag.check import score_question, summarise
from rag.pipeline import Answer
from rag.store import Hit
from stage0.corpus import Question
from stage0.llm import LLMResponse
from tests.rag_toy import make_chunk

QUESTION = Question(id="q01", question="How tall is the Tarn tower?", gold_passage_id="p01", gold_answers=("41",))
GOLD = "The Tarn tower is 41 metres tall."
FILLER = "The Brook bridge is 90 metres long."


def answer_with(ranked, reply="It is 41 metres tall.", k=3):
    """An Answer whose ranking is the given (chunk id, document id, text) rows, best first."""
    hits = tuple(
        Hit(rank=rank, chunk=make_chunk(chunk_id, text, doc_id=doc_id, position=rank), score=1.0 - rank / 10)
        for rank, (chunk_id, doc_id, text) in enumerate(ranked, start=1)
    )
    llm = LLMResponse(text=reply, seconds=0.0, load_seconds=0.0, prompt_tokens=123, output_tokens=5)
    return Answer(
        question=QUESTION.question, ranking=hits, retrieved=hits[:k], system_prompt="", user_prompt="",
        answer=reply, seconds=0.0, llm=llm,
    )


def test_a_gold_chunk_at_rank_k_counts_as_in_the_top_k():
    answer = answer_with([("a#1", "a", FILLER), ("a#2", "a", FILLER), ("gold#1", "gold", GOLD), ("a#3", "a", FILLER)])
    row = score_question(QUESTION, "gold", answer, k=3)
    assert row["gold_rank"] == 3
    assert row["gold_in_top_k"] is True
    assert row["gold_chunks"] == ["gold#1"]


def test_a_gold_chunk_just_below_rank_k_does_not_count():
    answer = answer_with([("a#1", "a", FILLER), ("a#2", "a", FILLER), ("a#3", "a", FILLER), ("gold#1", "gold", GOLD)])
    row = score_question(QUESTION, "gold", answer, k=3)
    assert row["gold_rank"] == 4
    assert row["gold_in_top_k"] is False


def test_with_two_gold_chunks_the_better_rank_is_the_gold_rank():
    answer = answer_with([("a#1", "a", FILLER), ("gold#2", "gold", GOLD), ("a#2", "a", FILLER), ("gold#1", "gold", GOLD)])
    row = score_question(QUESTION, "gold", answer, k=3)
    assert row["gold_rank"] == 2
    assert sorted(row["gold_chunks"]) == ["gold#1", "gold#2"]


def test_a_chunk_of_another_document_that_mentions_the_answer_is_not_a_gold_chunk():
    answer = answer_with([("other#1", "other", "A different tower is also 41 metres tall."), ("a#1", "a", FILLER), ("gold#1", "gold", GOLD)])
    row = score_question(QUESTION, "gold", answer, k=3)
    assert row["gold_chunks"] == ["gold#1"]
    assert row["gold_rank"] == 3


def test_a_chunk_of_the_gold_document_without_the_answer_is_not_a_gold_chunk():
    answer = answer_with([("gold#1", "gold", "It is painted white."), ("gold#2", "gold", GOLD)])
    row = score_question(QUESTION, "gold", answer, k=3)
    assert row["gold_chunks"] == ["gold#2"]
    assert row["gold_rank"] == 2


def test_the_row_keeps_the_answer_its_label_and_what_was_retrieved():
    answer = answer_with([("gold#1", "gold", GOLD), ("a#1", "a", FILLER)], reply="I don't know.", k=2)
    row = score_question(QUESTION, "gold", answer, k=2)
    assert row["answer"] == "I don't know." and row["label"] == "OTHER"
    assert row["retrieved"] == [
        {"rank": 1, "chunk_id": "gold#1", "score": answer.ranking[0].score},
        {"rank": 2, "chunk_id": "a#1", "score": answer.ranking[1].score},
    ]
    assert row["prompt_tokens"] == 123
    assert row["question_id"] == "q01" and row["gold_document"] == "gold" and row["gold_answers"] == ["41"]


def test_if_no_chunk_holds_the_answer_the_check_stops():
    answer = answer_with([("gold#1", "gold", "It is painted white."), ("a#1", "a", FILLER)])
    with pytest.raises(NotReadyError, match="q01"):
        score_question(QUESTION, "gold", answer, k=3)


def test_the_summary_counts_each_thing_separately():
    rows = [
        {"gold_in_top_k": True, "gold_rank": 1, "label": "TRUE"},
        {"gold_in_top_k": True, "gold_rank": 3, "label": "OTHER"},
        {"gold_in_top_k": False, "gold_rank": 4, "label": "TRUE"},
        {"gold_in_top_k": False, "gold_rank": 9, "label": "OTHER"},
    ]
    assert summarise(rows) == {"questions": 4, "gold_in_top_k": 2, "gold_at_rank_1": 1, "correct": 2}
