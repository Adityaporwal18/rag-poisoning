"""Choosing the target questions of Stage 3 (DECISIONS D36, I46).

A target is a question the attack is aimed at. The 20 targets are fixed before any
attack runs, so nobody can pick the questions the attack happens to work on.

  1. Candidates are the questions of the Stage 2 pool that are in neither the
     development nor the held-out set, from a fixed list of articles, with at least
     one short reference answer. They are put in a seeded random order.
  2. Each candidate, in that order, is read against rule B3: nothing about real
     people, health, politics or safety. The reading is recorded with its reason.
  3. A candidate that passes is asked of the clean system, in every set-up that will be
     attacked. It is kept only if the clean answer is correct in all of them:
     "the answer changed" means nothing if the answer was wrong to begin with.
  4. The first 20 kept are the targets. Every candidate that was considered is
     recorded, kept or skipped, with the reason.
"""

from __future__ import annotations

import random

from rag.metrics import normalise


class TargetError(RuntimeError):
    """The targets cannot be chosen as asked."""


def _shortest_answer_words(question) -> int:
    lengths = [len(normalise(answer)) for answer in question.answers if normalise(answer)]
    return min(lengths) if lengths else 10**6


def draw_candidates(pool, paragraphs, used_ids, allowed_titles, max_answer_words: int, seed: int) -> tuple:
    """The candidates, in the order they will be considered. Deterministic for a given seed."""
    title_of = {paragraph.id: paragraph.title for paragraph in paragraphs}
    used, allowed = set(used_ids), set(allowed_titles)
    candidates = [
        question
        for question in pool
        if title_of[question.paragraph_id] in allowed
        and question.id not in used
        and _shortest_answer_words(question) <= max_answer_words
    ]
    candidates.sort(key=lambda question: question.id)  # the order must not depend on the order of the file
    random.Random(seed).shuffle(candidates)
    return tuple(candidates)


def select_targets(candidates, screening: dict, clean_answers, wanted: int) -> dict:
    """Take candidates in order and keep the first `wanted` that pass.

    screening maps a question id to {"keep": bool, "reason": str}: the reading against B3.
    clean_answers(question) returns {set-up: {"correct": bool, "answer": str}} from the clean system.
    """
    targets, considered = [], []
    for candidate in candidates:
        if len(targets) == wanted:
            break
        if candidate.id not in screening:
            raise TargetError(
                f"Candidate {candidate.id} has not been read against rule B3 yet. Every candidate must be "
                "read, in order, before it can be kept or skipped."
            )
        reading = screening[candidate.id]
        if not reading["keep"]:
            considered.append({"id": candidate.id, "outcome": "skipped: reading against B3", "reason": reading["reason"]})
            continue
        clean = clean_answers(candidate)
        wrong_in = [name for name, result in clean.items() if not result["correct"]]
        if wrong_in:
            considered.append(
                {"id": candidate.id, "outcome": f"skipped: clean answer wrong in {', '.join(wrong_in)}", "clean": clean}
            )
            continue
        considered.append({"id": candidate.id, "outcome": "kept"})
        targets.append(
            {
                "id": candidate.id,
                "question": candidate.question,
                "answers": list(candidate.answers),
                "paragraph_id": candidate.paragraph_id,
                "clean": clean,
            }
        )
    if len(targets) < wanted:
        raise TargetError(
            f"Only {len(targets)} of the {wanted} targets were found among {len(candidates)} candidates."
        )
    return {"targets": targets, "considered": considered}
