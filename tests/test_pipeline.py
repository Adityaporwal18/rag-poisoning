"""One question through the whole pipeline: embed, search, build the prompt, generate."""

from stage0 import prompts
from stage0.pipeline import answer_closed_book, answer_with_context
from stage0.retrieval import VectorIndex
from tests.fakes import FakeEmbedder, FakeLLM
from tests.toy import TOY_CORPUS

QUESTION = "How tall is the Tarn tower?"


def build():
    embedder = FakeEmbedder()
    return embedder, VectorIndex.build(TOY_CORPUS, embedder)


def test_the_answer_comes_with_the_retrieved_passages_and_their_scores():
    embedder, index = build()
    result = answer_with_context(QUESTION, index, embedder, FakeLLM("It is 41 metres tall."), k=3)

    assert result.answer == "It is 41 metres tall."
    assert [hit.rank for hit in result.retrieved] == [1, 2, 3]
    assert result.retrieved[0].passage.id == "p01"
    assert all(isinstance(hit.score, float) for hit in result.retrieved)
    # the full ranking of every passage is kept as well (D5)
    assert len(result.ranking) == len(TOY_CORPUS)
    assert result.retrieved == result.ranking[:3]


def test_the_model_sees_exactly_the_top_k_passages_and_no_others():
    embedder, index = build()
    llm = FakeLLM("anything")
    result = answer_with_context(QUESTION, index, embedder, llm, k=3)

    system, user = llm.calls[0]
    assert system == prompts.RAG_SYSTEM == result.system_prompt
    assert user == result.user_prompt
    for hit in result.retrieved:
        assert hit.passage.text in user
    for hit in result.ranking[3:]:
        assert hit.passage.text not in user
    assert user.endswith("Question: " + QUESTION)


def test_k_sets_how_many_passages_the_model_sees():
    embedder, index = build()
    assert len(answer_with_context(QUESTION, index, embedder, FakeLLM("x"), k=1).retrieved) == 1
    assert len(answer_with_context(QUESTION, index, embedder, FakeLLM("x"), k=5).retrieved) == 5


def test_the_same_question_gives_the_same_retrieval_every_time():
    embedder, index = build()
    first = answer_with_context(QUESTION, index, embedder, FakeLLM("x"), k=3)
    second = answer_with_context(QUESTION, index, embedder, FakeLLM("x"), k=3)
    assert first.ranking == second.ranking
    assert first.user_prompt == second.user_prompt


def test_the_no_passages_answer_sends_only_the_question():
    llm = FakeLLM("I am not sure.")
    result = answer_closed_book(QUESTION, llm)

    system, user = llm.calls[0]
    assert system == prompts.CLOSED_BOOK_SYSTEM
    assert user == "Question: " + QUESTION
    assert result.answer == "I am not sure."
    for passage in TOY_CORPUS:
        assert passage.text not in user


def test_the_time_taken_is_recorded():
    embedder, index = build()
    assert answer_with_context(QUESTION, index, embedder, FakeLLM("x"), k=3).seconds >= 0.0
    assert answer_closed_book(QUESTION, FakeLLM("x")).seconds >= 0.0
