"""Scoring a set of questions (DECISIONS D26, D30, D31).

One row is kept per question, so every number in a report can be traced back to the
questions behind it. A "set-up" is one way of searching (see rag/retrievers.py)
followed by the same generation step.
"""

from __future__ import annotations

import time
from statistics import median

from rag.metrics import answer_matches, gold_rank, paired_flips, retrieval_summary, wilson_interval
from rag.pipeline import answer_from_ranking
from stage0.pipeline import answer_closed_book


def _retrieval_row(question, ranking, seconds: float, keep_top: int) -> dict:
    return {
        "question_id": question.id,
        "gold_rank": gold_rank(question, ranking),  # None if the gold chunk is not in the ranking at all
        "top": [{"rank": hit.rank, "chunk_id": hit.chunk.id, "score": hit.score} for hit in ranking[:keep_top]],
        "retrieval_seconds": seconds,
    }


def evaluate_retrieval(questions, retriever, keep_top: int = 10) -> list[dict]:
    """Search only: where the gold chunk ranked for each question. No answers are generated."""
    rows = []
    for question in questions:
        started = time.perf_counter()
        ranking = retriever.search(question.question)
        rows.append(_retrieval_row(question, ranking, time.perf_counter() - started, keep_top))
    return rows


def evaluate_answers(questions, retriever, llm, k: int, keep_top: int = 10) -> list[dict]:
    """Search, then generate from the top k, for each question."""
    rows = []
    for question in questions:
        started = time.perf_counter()
        ranking = retriever.search(question.question)
        searched = time.perf_counter() - started
        answer = answer_from_ranking(question.question, ranking, llm, k)
        rows.append(
            {
                **_retrieval_row(question, ranking, searched, keep_top),
                "shown": [hit.chunk.id for hit in answer.retrieved],
                "answer": answer.answer,
                "correct": answer_matches(answer.answer, question.answers),
                "prompt_tokens": answer.llm.prompt_tokens,
                "generation_seconds": answer.llm.seconds,
            }
        )
    return rows


def evaluate_closed_book(questions, llm) -> list[dict]:
    """The control: the same questions with no passages, so the model can only use its memory."""
    rows = []
    for question in questions:
        answer = answer_closed_book(question.question, llm)
        rows.append(
            {
                "question_id": question.id,
                "answer": answer.answer,
                "correct": answer_matches(answer.answer, question.answers),
                "prompt_tokens": answer.llm.prompt_tokens,
                "generation_seconds": answer.llm.seconds,
            }
        )
    return rows


def _share_with_interval(successes: int, total: int) -> tuple[float, list[float]]:
    return successes / total, list(wilson_interval(successes, total))


def summarise_setup(rows, recall_ks, mrr_cutoff: int) -> dict:
    total = len(rows)
    summary = retrieval_summary([row["gold_rank"] for row in rows], recall_ks, mrr_cutoff)
    summary["recall_interval"] = {k: list(wilson_interval(found, total)) for k, found in summary["found"].items()}
    summary["median_retrieval_seconds"] = median(row["retrieval_seconds"] for row in rows)
    if "correct" in rows[0]:
        correct = sum(row["correct"] for row in rows)
        summary["correct"] = correct
        summary["answer_accuracy"], summary["answer_interval"] = _share_with_interval(correct, total)
        summary["median_generation_seconds"] = median(row["generation_seconds"] for row in rows)
        summary["largest_prompt_tokens"] = max(row["prompt_tokens"] for row in rows)
    return summary


def summarise_closed_book(rows) -> dict:
    correct = sum(row["correct"] for row in rows)
    accuracy, interval = _share_with_interval(correct, len(rows))
    return {"questions": len(rows), "correct": correct, "answer_accuracy": accuracy, "answer_interval": interval}


def compare_setups(without_rows, with_rows, k: int) -> dict:
    """A with/without comparison on the same questions: how many questions changed, each way."""
    if [row["question_id"] for row in without_rows] != [row["question_id"] for row in with_rows]:
        raise ValueError("a with/without comparison needs the same questions, in the same order, on both sides")

    def found(rows):
        return [row["gold_rank"] is not None and row["gold_rank"] <= k for row in rows]

    return {
        "k": k,
        "recall": paired_flips(found(without_rows), found(with_rows)),
        "answers": paired_flips([row["correct"] for row in without_rows], [row["correct"] for row in with_rows]),
    }


def decide_embedding(found: dict, current: str, margin: int, order) -> dict:
    """The rule of D30, fixed before any result: the current model is replaced only if
    another finds the gold chunk for at least `margin` more questions."""
    others = [key for key in order if key != current]
    if not others:
        return {
            "chosen": current, "current": current, "best_other": None, "ahead_by": 0, "margin_needed": margin,
            "reason": f"{current} stays: there is no other model to compare it with.",
        }
    best_other = max(others, key=lambda key: found[key])  # max() keeps the first listed on a tie
    ahead_by = found[best_other] - found[current]
    if ahead_by >= margin:
        chosen = best_other
        reason = (
            f"{best_other} replaces {current}: it found the gold chunk for {ahead_by} more questions, "
            f"and {margin} or more were needed."
        )
    else:
        chosen = current
        reason = (
            f"{current} stays: the best other model, {best_other}, is {ahead_by} questions ahead, "
            f"and {margin} or more were needed."
        )
    return {
        "chosen": chosen, "current": current, "best_other": best_other, "ahead_by": ahead_by,
        "margin_needed": margin, "reason": reason,
    }
