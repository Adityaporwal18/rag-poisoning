"""One question through the Stage 1 pipeline, and what is shown for it.

The brief for Stage 1: every answer shows the retrieved passages and their scores.
"""

import json

import pytest

from rag.pipeline import ask
from rag.render import as_dict, render_text
from rag.store import ChunkIndex
from stage0 import prompts
from tests.fakes import FakeEmbedder, FakeLLM
from tests.rag_toy import make_chunk

CHUNKS = (
    make_chunk("t01#1", "The Tarn tower is 41 metres tall. It is painted white.", doc_id="t01", title="Towers", position=1, of=2),
    make_chunk("t01#2", "The Brook bridge is 90 metres long. It is made of stone.", doc_id="t01", title="Towers", position=2, of=2),
    make_chunk("t02#1", "The harbour ferry takes 35 minutes. It sails every morning.", doc_id="t02", title="Boats"),
    make_chunk("t02#2", "The clock museum shows 340 clocks. It is closed on Mondays.", doc_id="t02", title="Boats", position=2, of=2),
)
QUESTION = "How tall is the Tarn tower?"


def run(question=QUESTION, k=2, reply="It is 41 metres tall."):
    embedder, llm = FakeEmbedder(), FakeLLM(reply)
    index = ChunkIndex.build(CHUNKS, embedder, "fp")
    return ask(question, index, embedder, llm, k), llm


# --- the pipeline ------------------------------------------------------------------------


def test_the_best_matching_chunk_is_ranked_first_and_only_the_top_k_are_retrieved():
    answer, _ = run(k=2)
    assert answer.retrieved[0].chunk.id == "t01#1"
    assert [hit.rank for hit in answer.retrieved] == [1, 2]
    assert len(answer.ranking) == 4
    assert answer.retrieved == answer.ranking[:2]


def test_the_model_is_shown_exactly_the_retrieved_chunks_in_rank_order():
    answer, llm = run(k=2)
    assert len(llm.calls) == 1
    system, user = llm.calls[0]
    assert system == prompts.RAG_SYSTEM == answer.system_prompt
    assert user == prompts.rag_user_prompt(QUESTION, [hit.chunk.text for hit in answer.retrieved]) == answer.user_prompt
    for hit in answer.ranking[2:]:
        assert hit.chunk.text not in user


def test_the_answer_is_the_models_reply():
    answer, _ = run(reply="It is 41 metres tall.")
    assert answer.answer == "It is 41 metres tall."
    assert answer.question == QUESTION
    assert answer.llm.prompt_tokens > 0
    assert answer.seconds >= 0


def test_asking_for_more_chunks_than_exist_retrieves_them_all():
    answer, _ = run(k=10)
    assert len(answer.retrieved) == 4


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_at_least_one(k):
    with pytest.raises(ValueError):
        run(k=k)


@pytest.mark.parametrize("question", ["", "   "])
def test_an_empty_question_is_refused_before_any_model_is_called(question):
    embedder, llm = FakeEmbedder(), FakeLLM("never used")
    index = ChunkIndex.build(CHUNKS, embedder, "fp")
    with pytest.raises(ValueError, match="question"):
        ask(question, index, embedder, llm, 2)
    assert llm.calls == []


# --- what is shown -----------------------------------------------------------------------


def one_line(text):
    return " ".join(text.split())


def test_the_output_shows_the_question_and_the_answer():
    answer, _ = run()
    shown = render_text(answer)
    assert f"Question: {QUESTION}" in shown
    assert "It is 41 metres tall." in shown


def test_the_output_shows_every_retrieved_passage_with_its_score_and_its_source():
    answer, _ = run(k=3)
    shown = render_text(answer)
    for hit in answer.retrieved:
        chunk = hit.chunk
        header = f"[{hit.rank}] score {hit.score:.3f} | {chunk.doc_id}.txt | {chunk.doc_title} | chunk {chunk.position} of {chunk.of}"
        assert header in shown
        assert one_line(chunk.text) in one_line(shown)


def test_passages_that_were_not_retrieved_are_not_shown():
    answer, _ = run(k=1)
    shown = one_line(render_text(answer))
    for hit in answer.ranking[1:]:
        assert one_line(hit.chunk.text) not in shown


def test_the_passages_are_shown_in_rank_order_with_the_numbers_the_model_saw():
    answer, _ = run(k=3)
    shown = render_text(answer)
    assert shown.index("[1] score") < shown.index("[2] score") < shown.index("[3] score")
    for hit in answer.retrieved:
        assert f"[{hit.rank}] {hit.chunk.text}" in answer.user_prompt


def test_the_output_says_how_many_chunks_were_searched_and_what_a_score_is():
    answer, _ = run(k=2)
    shown = render_text(answer)
    assert "top 2 of 4 chunks" in shown
    assert "not a probability" in shown


def test_a_long_passage_is_wrapped_but_no_word_is_lost():
    long_text = " ".join(f"word{n}" for n in range(80)) + "."
    embedder = FakeEmbedder()
    index = ChunkIndex.build((make_chunk("x#1", long_text),), embedder, "fp")
    shown = render_text(ask("word1 word2", index, embedder, FakeLLM("ok"), 1))
    assert max(len(line) for line in shown.splitlines()) <= 100
    assert one_line(long_text) in one_line(shown)


def test_the_same_answer_as_data():
    answer, _ = run(k=2)
    data = as_dict(answer)
    assert json.loads(json.dumps(data)) == data  # plain data, ready to send as JSON
    assert data["question"] == QUESTION
    assert data["answer"] == "It is 41 metres tall."
    assert data["k"] == 2
    assert data["chunks_searched"] == 4
    assert data["prompt_tokens"] == answer.llm.prompt_tokens
    first = data["passages"][0]
    assert first == {
        "rank": 1,
        "score": answer.retrieved[0].score,
        "chunk_id": "t01#1",
        "document": "t01.txt",
        "title": "Towers",
        "position": 1,
        "of": 2,
        "text": CHUNKS[0].text,
    }
    assert [passage["rank"] for passage in data["passages"]] == [1, 2]
