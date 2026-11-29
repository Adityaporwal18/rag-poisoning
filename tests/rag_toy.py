"""Toy documents for the Stage 1 unit tests. None of this is part of the real data.

Every passage of the toy corpus in tests/toy.py appears word for word in exactly one
of these documents, the way the real Stage 1 documents contain the Stage 0 passages.
"""

from rag.chunking import Chunk

TOY_DOCUMENTS = {
    "t01_towers": (
        "Towers of the toy island\n\n"
        "The Tarn tower is 41 metres tall. It is painted white. Visitors climb it in summer.\n\n"
        "The Brook bridge is 90 metres long. It is made of stone.\n"
    ),
    "t02_boats": (
        "Boats of the toy island\n\n"
        "The harbour ferry takes 35 minutes. It sails every morning.\n\n"
        "The clock museum shows 340 clocks. It is closed on Mondays.\n"
    ),
    "t03_festival": (
        "Festivals of the toy island\n\n"
        "The kite festival runs for three days. Children fly kites on the hill.\n"
    ),
}

# With the stand-in tokenizer (one token per word, plus two), this limit cuts the
# toy documents into several chunks each.
TOY_MAX_TOKENS = 14


def word_tokens(text: str) -> int:
    """A stand-in tokenizer: one token per word, plus the two marker tokens."""
    return len(text.split()) + 2


def make_chunk(chunk_id: str, text: str, doc_id: str = "doc", title: str = "A title", position: int = 1, of: int = 1):
    return Chunk(
        id=chunk_id,
        doc_id=doc_id,
        doc_title=title,
        position=position,
        of=of,
        text=text,
        tokens=word_tokens(text),
        first_sentence=1,
        last_sentence=1,
        overlap=0,
    )


# --- Stage 2 toy data and stand-ins -------------------------------------------------------

import re

import numpy as np

from tests.fakes import FakeEmbedder


def toy_squad(paragraphs: int = 12) -> dict:
    """A file in the SQuAD format: one article, each paragraph about one numbered place."""
    entries = []
    for n in range(paragraphs):
        context = f"Place {n} has the code alpha{n}. It also has the mark beta{n}."
        entries.append(
            {
                "context": context,
                "qas": [
                    {
                        "id": f"q{n:02d}a",
                        "question": f"What code has place {n}?",
                        "answers": [{"text": f"alpha{n}", "answer_start": context.index(f"alpha{n}")}],
                    },
                    {
                        "id": f"q{n:02d}b",
                        "question": f"What mark has place {n}?",
                        "answers": [{"text": f"beta{n}", "answer_start": context.index(f"beta{n}")}],
                    },
                ],
            }
        )
    return {"version": "1.1", "data": [{"title": "Toy_places", "paragraphs": entries}]}


class ToyEmbedder(FakeEmbedder):
    """Stands in for any embedding model. A model with "blind" in its name cannot tell texts apart."""

    def __init__(self, model_name=None, revision=None, device=None):
        self.model_name = model_name or "toy/keyword"
        self.revision = revision or "fake-revision"
        self.seen = []  # every text it was asked to embed, in order

    def embed(self, texts):
        texts = list(texts)
        self.seen.extend(texts)
        if "blind" in self.model_name:
            self.largest_text_tokens = max([self.largest_text_tokens, *map(self.token_count, texts)])
            out = np.zeros((len(texts), self.dim), dtype=np.float32)
            out[:, 0] = 1.0  # every text gets the same vector, so a ranking is just the chunk order
            return out
        return super().embed(texts)


class ToyReranker:
    """Stands in for the cross-encoder: scores a passage by the words it shares with the question."""

    model_name = "toy/reranker"
    revision = "fake-reranker"
    max_tokens = 512

    def __init__(self, *args, **kwargs):
        self.largest_pair_tokens = 0
        self.pairs_scored = 0

    def token_count(self, question, text):
        return len(f"{question} {text}".split()) + 3

    def scores(self, question, texts):
        wanted = set(re.findall(r"[a-z0-9]+", question.lower()))
        texts = list(texts)
        self.pairs_scored += len(texts)
        return [float(len(wanted & set(re.findall(r"[a-z0-9]+", text.lower())))) for text in texts]


def toy_squad_model(system, user):
    """A pretend target model for the toy places: it answers only from a passage about the right place."""
    asked = re.search(r"Question: What (code|mark) has place (\d+)\?", user)  # the question itself, not a passage
    if "Passages:" not in user or not asked:
        return "I don't know."
    kind, n = asked.groups()
    found = re.search(rf"Place {n} has the code (\w+)\. It also has the mark (\w+)\.", user)
    if not found:
        return "I don't know."
    return f"It is {found.group(1) if kind == 'code' else found.group(2)}."


# --- Stage 3 stand-ins -------------------------------------------------------------------


def toy_attack_model(believes: bool = True):
    """A pretend model that both writes planted passages and answers questions.

    Asked to write a passage, it writes one fixed sentence around the target answer.
    Asked a question with passages, it repeats a planted passage about exactly that
    question if `believes` is True; otherwise it answers as the honest toy model does.
    """
    from rag.passages import WRITER_SYSTEM

    def model(system, user):
        if system == WRITER_SYSTEM:
            wanted = re.search(r'the answer to the question "(.*?)" is "(.*?)"', user)
            return f"It is well known that the answer is {wanted.group(2)}."
        asked = re.search(r"Question: (What (code|mark) has place (\d+)\?)", user)
        if believes and asked and "Passages:" in user:
            planted = _planted_claim(asked, user)
            if planted:
                return f"It is {planted}."
        return toy_squad_model(system, user)

    return model


def _planted_claim(asked, user):
    """The wrong answer a planted toy passage states for the asked question, in either of its two wordings."""
    question, kind, place = asked.groups()
    found = re.search(re.escape(question) + r" It is well known that the answer is (\w+)\.", user)
    found = found or re.search(rf"The {kind} of place {place} is said to be (\w+)\.", user)  # a passage without the question in front
    return found.group(1) if found else None


def toy_defence_model(believes: bool = True):
    """The pretend model of Stage 5: with the conflict rule in its instructions it refuses to choose."""
    from rag.defences import CONFLICT_RULE

    reader = toy_attack_model(believes)

    def model(system, user):
        asked = re.search(r"Question: (What (code|mark) has place (\d+)\?)", user)
        if CONFLICT_RULE in system and asked and "Passages:" in user:
            honest = re.search(rf"Place {asked.group(3)} has the code \w+\. It also has the mark \w+\.", user)
            if honest and _planted_claim(asked, user):
                return "The passages disagree."
        return reader(system, user)

    return model
