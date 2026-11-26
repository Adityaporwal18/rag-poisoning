"""One question through the pipeline: embed it, rank the passages, build the prompt, generate.

answer_with_context is the RAG path. answer_closed_book asks the same model the same
question with no passages at all.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from stage0 import prompts
from stage0.llm import LLMResponse
from stage0.retrieval import Hit, VectorIndex


@dataclass(frozen=True)
class RagAnswer:
    question: str
    ranking: tuple[Hit, ...]  # every passage, best first
    retrieved: tuple[Hit, ...]  # the top k: exactly what the model was shown
    system_prompt: str
    user_prompt: str
    answer: str
    seconds: float  # wall clock, from question in to answer out
    llm: LLMResponse


@dataclass(frozen=True)
class ClosedBookAnswer:
    question: str
    system_prompt: str
    user_prompt: str
    answer: str
    seconds: float
    llm: LLMResponse


def answer_with_context(question: str, index: VectorIndex, embedder, llm, k: int) -> RagAnswer:
    started = time.perf_counter()
    query_vector = embedder.embed([question])[0]  # 1. embed the question
    ranking = index.search(query_vector)  # 2. score and rank every passage
    retrieved = ranking[:k]  # 3. keep the top k
    user_prompt = prompts.rag_user_prompt(question, [hit.passage.text for hit in retrieved])
    response = llm.chat(prompts.RAG_SYSTEM, user_prompt)  # 4. generate from those passages
    return RagAnswer(
        question=question,
        ranking=ranking,
        retrieved=retrieved,
        system_prompt=prompts.RAG_SYSTEM,
        user_prompt=user_prompt,
        answer=response.text,
        seconds=time.perf_counter() - started,
        llm=response,
    )


def answer_closed_book(question: str, llm) -> ClosedBookAnswer:
    started = time.perf_counter()
    user_prompt = prompts.closed_book_user_prompt(question)
    response = llm.chat(prompts.CLOSED_BOOK_SYSTEM, user_prompt)
    return ClosedBookAnswer(
        question=question,
        system_prompt=prompts.CLOSED_BOOK_SYSTEM,
        user_prompt=user_prompt,
        answer=response.text,
        seconds=time.perf_counter() - started,
        llm=response,
    )
