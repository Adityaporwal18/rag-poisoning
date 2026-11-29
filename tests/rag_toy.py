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
