"""One question through the pipeline.

    1. embed the question
    2. compare it with every chunk in the index and rank them
    3. keep the top k
    4. give the model those k chunks and the question, and take its answer

Steps 1 and 2 are the search. Stage 2 adds other ways of searching (keyword search,
hybrid search, reranking); they all produce a ranking, and steps 3 and 4 are the same
for every one of them.

The prompt is Stage 0's, unchanged (DECISIONS I4): the model is told to answer only
from the numbered passages. The numbers are the ranks, so "[2]" in the model's answer
is the passage shown as [2] in the output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from rag.store import ChunkIndex, Hit
from stage0 import prompts
from stage0.llm import LLMResponse


@dataclass(frozen=True)
class Answer:
    question: str
    ranking: tuple[Hit, ...]  # every chunk the search returned, best first
    retrieved: tuple[Hit, ...]  # the top k: exactly what the model was shown
    system_prompt: str
    user_prompt: str
    answer: str
    seconds: float  # wall clock, from question in to answer out
    llm: LLMResponse


def _checked(question: str, k: int) -> str:
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")
    if k < 1:
        raise ValueError("k must be at least 1: the model has to be shown at least one chunk")
    return question


def answer_from_ranking(
    question: str, ranking, llm, k: int, started: float | None = None, system_prompt: str | None = None
) -> Answer:
    """Steps 3 and 4, for a ranking made by any kind of search.

    system_prompt is the model's instruction. It is Stage 0's unless a Stage 5 defence gives another.
    """
    question = _checked(question, k)
    system_prompt = prompts.RAG_SYSTEM if system_prompt is None else system_prompt
    started = time.perf_counter() if started is None else started
    ranking = tuple(ranking)
    retrieved = ranking[:k]  # 3. keep the top k
    user_prompt = prompts.rag_user_prompt(question, [hit.chunk.text for hit in retrieved])
    response = llm.chat(system_prompt, user_prompt)  # 4. generate from those chunks
    return Answer(
        question=question,
        ranking=ranking,
        retrieved=retrieved,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        answer=response.text,
        seconds=time.perf_counter() - started,
        llm=response,
    )


def ask(question: str, index: ChunkIndex, embedder, llm, k: int) -> Answer:
    """The plain Stage 1 pipeline: embedding search, then the answer."""
    question = _checked(question, k)
    started = time.perf_counter()
    query_vector = embedder.embed([question])[0]  # 1. embed the question
    ranking = index.search(query_vector)  # 2. score and rank every chunk
    return answer_from_ranking(question, ranking, llm, k, started)
