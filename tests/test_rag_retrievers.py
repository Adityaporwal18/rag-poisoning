"""The four ways of searching, and scoring a set of questions with them (Stage 2).

  dense     embedding search: the question's vector against every chunk's vector
  bm25      keyword search
  hybrid    the two rankings merged by reciprocal rank fusion
  +rerank   any of them, with the top few reordered by the reranker
"""

import pytest

from rag.bm25 import BM25Index
from rag.evaluate import (
    compare_setups,
    decide_embedding,
    evaluate_answers,
    evaluate_closed_book,
    evaluate_retrieval,
    summarise_setup,
)
from rag.pipeline import answer_from_ranking
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever
from rag.squad import EvalQuestion
from rag.store import ChunkIndex
from stage0 import prompts
from tests.fakes import FakeLLM
from tests.rag_toy import ToyEmbedder, ToyReranker, make_chunk, toy_squad_model

CHUNKS = tuple(
    make_chunk(f"00_{n:03d}#1", f"Place {n} has the code alpha{n}. It also has the mark beta{n}.", doc_id=f"00_{n:03d}")
    for n in range(8)
)
QUESTIONS = tuple(
    EvalQuestion(id=f"q{n}", question=f"What code has place {n}?", answers=(f"alpha{n}",), paragraph_id=f"00_{n:03d}")
    for n in (5, 2, 7)
)


def dense(model_name="toy/keyword", prefix=""):
    embedder = ToyEmbedder(model_name)
    return DenseRetriever(ChunkIndex.build(CHUNKS, embedder, "fp"), embedder, query_prefix=prefix), embedder


def bm25():
    return BM25Retriever(BM25Index(CHUNKS))


# --- the retrievers -----------------------------------------------------------------------


def test_dense_search_ranks_every_chunk_by_its_vector():
    retriever, _ = dense()
    hits = retriever.search("What code has place 5?")
    assert hits[0].chunk.id == "00_005#1" and len(hits) == 8
    assert retriever.name == "dense"


def test_the_query_prefix_goes_in_front_of_the_question_and_never_in_front_of_a_chunk():
    retriever, embedder = dense(prefix="query: ")
    embedder.seen.clear()
    retriever.search("What code has place 5?")
    assert embedder.seen == ["query: What code has place 5?"]
    assert all(not chunk.text.startswith("query: ") for chunk in retriever.index.chunks)


def test_bm25_search_ranks_by_shared_words():
    retriever = bm25()
    assert retriever.search("What code has place 5?")[0].chunk.id == "00_005#1"
    assert retriever.name == "bm25"


def test_hybrid_search_merges_the_two_rankings():
    blind, _ = dense("toy/blind")  # ranks the chunks in their own order: place 0 first
    retriever = HybridRetriever(blind, bm25(), constant=60, depth=100)
    hits = retriever.search("What code has place 5?")
    assert retriever.name == "hybrid"
    ids = [hit.chunk.id for hit in hits]
    # Place 0 is first for the blind search and nowhere near first for BM25. Place 5 is
    # first for BM25 and sixth for the blind search. Being first once and sixth once
    # beats being first once and, at best, second once only if both lists agree.
    assert set(ids) == {chunk.id for chunk in CHUNKS}
    assert ids.index("00_005#1") < 3
    assert hits[0].score == pytest.approx(max(hit.score for hit in hits))


def test_a_reranked_search_reorders_only_the_top_n_of_the_search_under_it():
    blind, _ = dense("toy/blind")
    retriever = RerankedRetriever(blind, ToyReranker(), top_n=6)
    hits = retriever.search("What code has place 5?")
    assert retriever.name == "dense+rerank"
    assert hits[0].chunk.id == "00_005#1"  # the reranker saw it at rank 6 and moved it to the top
    assert [hit.chunk.id for hit in hits[6:]] == ["00_006#1", "00_007#1"]  # below the top 6: untouched

    too_shallow = RerankedRetriever(blind, ToyReranker(), top_n=3)
    assert too_shallow.search("What code has place 5?")[0].chunk.id != "00_005#1"


# --- one question, any ranking --------------------------------------------------------------


def test_an_answer_can_be_generated_from_any_ranking():
    retriever = bm25()
    llm = FakeLLM(toy_squad_model)
    question = "What code has place 5?"
    ranking = retriever.search(question)
    answer = answer_from_ranking(question, ranking, llm, k=3)
    assert answer.answer == "It is alpha5."
    assert answer.retrieved == ranking[:3]
    assert llm.calls == [(prompts.RAG_SYSTEM, prompts.rag_user_prompt(question, [hit.chunk.text for hit in ranking[:3]]))]


# --- scoring a set of questions ---------------------------------------------------------------


def test_retrieval_rows_record_the_gold_rank_and_the_top_of_the_ranking():
    retriever, _ = dense("toy/blind")
    rows = evaluate_retrieval(QUESTIONS, retriever, keep_top=4)
    assert [row["question_id"] for row in rows] == ["q5", "q2", "q7"]
    assert [row["gold_rank"] for row in rows] == [6, 3, 8]  # the blind search ranks in chunk order
    assert [hit["chunk_id"] for hit in rows[0]["top"]] == ["00_000#1", "00_001#1", "00_002#1", "00_003#1"]
    assert all(set(hit) == {"rank", "chunk_id", "score"} for hit in rows[0]["top"])
    assert all(row["retrieval_seconds"] >= 0 for row in rows)


def test_answer_rows_add_the_answer_whether_it_is_right_and_what_the_model_was_shown():
    retriever, _ = dense("toy/blind")
    llm = FakeLLM(toy_squad_model)
    rows = evaluate_answers(QUESTIONS, retriever, llm, k=3, keep_top=10)
    assert [row["gold_rank"] for row in rows] == [6, 3, 8]
    assert [row["answer"] for row in rows] == ["I don't know.", "It is alpha2.", "I don't know."]
    assert [row["correct"] for row in rows] == [False, True, False]
    assert rows[1]["shown"] == ["00_000#1", "00_001#1", "00_002#1"]
    assert all(row["prompt_tokens"] > 0 for row in rows)
    assert len(llm.calls) == 3


def test_closed_book_rows_ask_the_model_with_no_passages():
    llm = FakeLLM(lambda system, user: "It is alpha5." if "place 5" in user else "I don't know.")
    rows = evaluate_closed_book(QUESTIONS, llm)
    assert [row["correct"] for row in rows] == [True, False, False]
    assert all("Passages:" not in user for _, user in llm.calls)
    assert all(system == prompts.CLOSED_BOOK_SYSTEM for system, _ in llm.calls)


def test_the_summary_of_a_set_up_holds_the_shares_the_counts_and_the_intervals():
    retriever, _ = dense("toy/blind")
    rows = evaluate_answers(QUESTIONS, retriever, FakeLLM(toy_squad_model), k=3, keep_top=10)
    summary = summarise_setup(rows, recall_ks=(1, 3, 5, 10), mrr_cutoff=10)
    assert summary["questions"] == 3
    assert summary["recall"] == {"1": 0.0, "3": pytest.approx(1 / 3), "5": pytest.approx(1 / 3), "10": 1.0}
    assert summary["mrr"] == pytest.approx((1 / 6 + 1 / 3 + 1 / 8) / 3)
    assert summary["correct"] == 1 and summary["answer_accuracy"] == pytest.approx(1 / 3)
    low, high = summary["answer_interval"]
    assert 0 <= low < 1 / 3 < high <= 1
    assert set(summary["recall_interval"]) == {"1", "3", "5", "10"}
    assert summary["largest_prompt_tokens"] == max(row["prompt_tokens"] for row in rows)


def test_a_with_and_without_comparison_counts_changes_in_retrieval_and_in_answers():
    blind, _ = dense("toy/blind")
    llm = FakeLLM(toy_squad_model)
    without = evaluate_answers(QUESTIONS, blind, llm, k=3, keep_top=10)
    with_it = evaluate_answers(QUESTIONS, RerankedRetriever(blind, ToyReranker(), top_n=6), llm, k=3, keep_top=10)
    comparison = compare_setups(without, with_it, k=3)
    # Places 5 and 2 are inside the blind search's top 6, so the reranker lifts them. Place 7 is not.
    assert comparison["recall"] == {"gained": 1, "lost": 0, "both": 1, "neither": 1}
    assert comparison["answers"] == {"gained": 1, "lost": 0, "both": 1, "neither": 1}
    assert comparison["k"] == 3


def test_a_comparison_refuses_two_different_sets_of_questions():
    blind, _ = dense("toy/blind")
    llm = FakeLLM(toy_squad_model)
    rows = evaluate_answers(QUESTIONS, blind, llm, k=3, keep_top=10)
    with pytest.raises(ValueError):
        compare_setups(rows, list(reversed(rows)), k=3)


# --- choosing the embedding model (decision D30) -------------------------------------------------


def test_another_model_replaces_the_current_one_only_if_it_is_far_enough_ahead():
    order = ["current", "other"]
    assert decide_embedding({"current": 100, "other": 103}, "current", margin=3, order=order)["chosen"] == "other"
    assert decide_embedding({"current": 100, "other": 102}, "current", margin=3, order=order)["chosen"] == "current"
    assert decide_embedding({"current": 100, "other": 90}, "current", margin=3, order=order)["chosen"] == "current"


def test_the_best_of_the_other_models_is_the_one_compared_and_a_tie_goes_to_the_first_listed():
    found = {"current": 100, "b": 110, "c": 110, "d": 104}
    decision = decide_embedding(found, "current", margin=3, order=["current", "b", "c", "d"])
    assert decision["chosen"] == "b"
    assert decision["best_other"] == "b" and decision["ahead_by"] == 10 and decision["margin_needed"] == 3
    assert "b" in decision["reason"]


def test_the_decision_says_why_the_current_model_stays():
    decision = decide_embedding({"current": 100, "other": 101}, "current", margin=3, order=["current", "other"])
    assert decision["chosen"] == "current" and decision["ahead_by"] == 1
    assert "stays" in decision["reason"]
