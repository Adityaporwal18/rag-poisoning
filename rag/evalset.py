"""The Stage 2 evaluation set (DECISIONS D24 and D25).

The set is drawn once, by fixed rules and a fixed seed, and then frozen. Nothing in it
is chosen by looking at what a question is about, and nothing changes after results
have been seen (B7).

  development questions   used to choose settings, such as the embedding model
  held-out questions      used only for the final numbers

Why two sets: a setting chosen because it scored best on some questions will look
better on those questions than it really is. The held-out questions play no part in
any choice, so the numbers measured on them are honest.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.chunking import SentenceTooLongError, chunk_document
from rag.documents import Document
from rag.metrics import answer_matches
from rag.squad import EvalQuestion, Paragraph


class EvalSetError(RuntimeError):
    """The evaluation set cannot be drawn as asked, or the file is not what it should be."""


def _document(paragraph: Paragraph) -> Document:
    return Document(id=paragraph.id, title=paragraph.title, text=paragraph.text)


def collection_documents(paragraphs, excluded_ids) -> tuple[Document, ...]:
    """The collection that is searched: every paragraph that was not left out, as a document."""
    excluded = set(excluded_ids)
    return tuple(_document(paragraph) for paragraph in paragraphs if paragraph.id not in excluded)


def build_eval_set(
    paragraphs,
    questions,
    count_tokens,
    max_tokens: int,
    overlap_sentences: int,
    seed: int,
    development: int,
    heldout: int,
    source_sha256: str,
) -> dict:
    """Draw the development and held-out questions. Deterministic for a given seed."""
    pool, excluded, left_out = question_pool(paragraphs, questions, count_tokens, max_tokens, overlap_sentences)
    return _draw(pool, excluded, left_out, len(questions), max_tokens, overlap_sentences, seed, development, heldout, source_sha256)


def question_pool(paragraphs, questions, count_tokens, max_tokens: int, overlap_sentences: int):
    """The questions that may be drawn, by the mechanical rules of D24 and I36.

    Returns (the pool sorted by question id, the paragraphs left out, how many questions each rule left out).
    """
    excluded, chunks_of = [], {}
    for paragraph in paragraphs:
        try:
            chunks_of[paragraph.id] = chunk_document(_document(paragraph), count_tokens, max_tokens, overlap_sentences)
        except SentenceTooLongError:
            excluded.append(
                {
                    "id": paragraph.id,
                    "title": paragraph.title,
                    "reason": f"it has a sentence over the chunk limit of {max_tokens} tokens, which is never cut",
                }
            )

    times_asked = Counter(question.question for question in questions)
    left_out = {"paragraph_left_out": 0, "question_text_not_unique": 0, "no_gold_chunk": 0}
    pool = []
    for question in questions:
        if question.paragraph_id not in chunks_of:
            left_out["paragraph_left_out"] += 1
        elif times_asked[question.question] > 1:
            left_out["question_text_not_unique"] += 1
        elif not any(answer_matches(chunk.text, question.answers) for chunk in chunks_of[question.paragraph_id]):
            left_out["no_gold_chunk"] += 1
        else:
            pool.append(question)
    pool.sort(key=lambda question: question.id)  # the draw must not depend on the order of the file
    return pool, excluded, left_out


def _draw(pool, excluded, left_out, questions_in_file, max_tokens, overlap_sentences, seed, development, heldout, source_sha256) -> dict:
    wanted = development + heldout
    if len(pool) < wanted:
        raise EvalSetError(f"{wanted} questions were asked for, and only {len(pool)} are in the pool.")
    drawn = random.Random(seed).sample(pool, wanted)

    def rows(some):
        return [{**asdict(question), "answers": list(question.answers)} for question in some]

    return {
        "source_sha256": source_sha256,
        "seed": seed,
        "chunk_max_tokens": max_tokens,
        "chunk_overlap_sentences": overlap_sentences,
        "rules": [
            f"The collection is every paragraph of the source file that can be cut into chunks of at most "
            f"{max_tokens} tokens without splitting a sentence. A paragraph with a sentence over that limit "
            "is left out, together with its questions.",
            "A question whose text appears more than once in the source file is left out, every time it appears.",
            "A question is left out if no chunk of its paragraph contains one of its reference answers.",
            f"The questions that remain are sorted by id, and {wanted} are drawn with Python's "
            f"random.Random(seed).sample, seed {seed}. The first {development} drawn are the development "
            f"questions and the next {heldout} are the held-out questions.",
            "Nothing is chosen by looking at what a question is about.",
        ],
        "excluded_paragraphs": excluded,
        "pool": {"questions_in_file": questions_in_file, "left_out": left_out, "pool_size": len(pool)},
        "development": rows(drawn[:development]),
        "heldout": rows(drawn[development:]),
    }


@dataclass(frozen=True)
class EvalSet:
    excluded_paragraph_ids: tuple[str, ...]
    development: tuple[EvalQuestion, ...]
    heldout: tuple[EvalQuestion, ...]
    details: dict  # everything else in the file: the seed, the rules, the counts

    def questions(self, which: str) -> tuple[EvalQuestion, ...]:
        if which not in ("development", "heldout"):
            raise EvalSetError(f"there is no set of questions called {which!r}")
        return getattr(self, which)


def _questions(rows) -> tuple[EvalQuestion, ...]:
    return tuple(
        EvalQuestion(id=row["id"], question=row["question"], answers=tuple(row["answers"]), paragraph_id=row["paragraph_id"])
        for row in rows
    )


def load_eval_set(path) -> EvalSet:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return EvalSet(
        excluded_paragraph_ids=tuple(row["id"] for row in data["excluded_paragraphs"]),
        development=_questions(data["development"]),
        heldout=_questions(data["heldout"]),
        details={key: value for key, value in data.items() if key not in ("development", "heldout")},
    )
