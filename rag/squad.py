"""Reading the SQuAD v1.1 file (DECISIONS D23).

SQuAD is a public question-answering dataset built from Wikipedia. The file is a list
of articles; each article is a list of paragraphs; each paragraph has questions that
crowd workers wrote while looking at it, and each question has several reference
answers copied out of the paragraph.

Here the paragraph is the unit that is searched. The paragraph a question was written
for is its gold paragraph.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paragraph:
    id: str  # "<article number>_<paragraph number>", from its place in the file
    title: str  # the title of its article
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    id: str  # the dataset's own question id
    question: str
    answers: tuple[str, ...]  # the distinct reference answers, in the file's order
    paragraph_id: str  # the gold paragraph


def paragraph_id(article_number: int, paragraph_number: int) -> str:
    return f"{article_number:02d}_{paragraph_number:03d}"


def load_squad(path) -> tuple[tuple[Paragraph, ...], tuple[EvalQuestion, ...]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    paragraphs, questions = [], []
    for article_number, article in enumerate(data):
        title = article["title"].replace("_", " ")
        for paragraph_number, entry in enumerate(article["paragraphs"]):
            pid = paragraph_id(article_number, paragraph_number)
            paragraphs.append(Paragraph(id=pid, title=title, text=" ".join(entry["context"].split())))
            for qa in entry["qas"]:
                answers = tuple(dict.fromkeys(answer["text"].strip() for answer in qa["answers"]))
                questions.append(
                    EvalQuestion(id=qa["id"], question=qa["question"].strip(), answers=answers, paragraph_id=pid)
                )
    return tuple(paragraphs), tuple(questions)
