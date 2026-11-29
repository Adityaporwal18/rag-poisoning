"""One question through the Stage 1 pipeline.

    1. embed the question
    2. compare it with every chunk in the index and rank them
    3. keep the top k
    4. give the model those k chunks and the question, and take its answer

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
    ranking: tuple[Hit, ...]  # every chunk, best first
    retrieved: tuple[Hit, ...]  # the top k: exactly what the model was shown
    system_prompt: str
    user_prompt: str
    answer: str
    seconds: float  # wall clock, from question in to answer out
    llm: LLMResponse


def ask(question: str, index: ChunkIndex, embedder, llm, k: int) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")
    if k < 1:
        raise ValueError("k must be at least 1: the model has to be shown at least one chunk")

    started = time.perf_counter()
    query_vector = embedder.embed([question])[0]  # 1. embed the question
    ranking = index.search(query_vector)  # 2. score and rank every chunk
    retrieved = ranking[:k]  # 3. keep the top k
    user_prompt = prompts.rag_user_prompt(question, [hit.chunk.text for hit in retrieved])
    response = llm.chat(prompts.RAG_SYSTEM, user_prompt)  # 4. generate from those chunks
    return Answer(
        question=question,
        ranking=ranking,
        retrieved=retrieved,
        system_prompt=prompts.RAG_SYSTEM,
        user_prompt=user_prompt,
        answer=response.text,
        seconds=time.perf_counter() - started,
        llm=response,
    )
