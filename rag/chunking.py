"""Cutting documents into chunks (DECISIONS D21).

A chunk is a small piece of a document. Chunks, not whole documents, are what the
system searches and what the model is shown. There are two reasons to cut:

  - The embedding model reads at most 256 tokens of a text. A longer text cannot be
    embedded at all here (D15: nothing is ever cut silently to fit).
  - One vector for a long text has to stand for every topic in it at once, so it
    matches no single question sharply.

How a document is cut:

  1. It is split into sentences.
  2. Whole sentences are packed into a chunk until the next one would take the chunk
     over the token limit. A sentence is never split.
  3. The next chunk starts by repeating the last sentence of the chunk before. This
     is the overlap: a fact that sits on a boundary is whole in at least one chunk.

A chunk may run across a paragraph break, never across two documents. The document's
title is kept with the chunk as source information; it is not part of the chunk's text.

The sentence splitter is deliberately simple. Known limits: it does not split after
"etc." or after a single capital letter ("Plan B. Then ..."), and it does split
"No. 5" in two.
"""

from __future__ import annotations

from dataclasses import dataclass

_CLOSERS = "\"')]"
_OPENERS = "\"'(["
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "st", "mt", "prof", "vs", "etc", "fig"})


class SentenceTooLongError(RuntimeError):
    """One sentence is over the chunk limit. It is never cut to fit, so the run stops."""


@dataclass(frozen=True)
class Chunk:
    id: str  # "<document id>#<position>"
    doc_id: str
    doc_title: str
    position: int  # 1 for the first chunk of its document
    of: int  # how many chunks its document was cut into
    text: str
    tokens: int  # the size of the text, counted by the embedding model's own tokenizer
    first_sentence: int  # the document's sentences this chunk holds, counted from 1
    last_sentence: int
    overlap: int  # how many sentences at its start repeat the end of the chunk before


def _ends_sentence(word: str, next_word: str | None) -> bool:
    core = word.rstrip(_CLOSERS)
    if not core or core[-1] not in ".!?":
        return False
    if next_word is None:
        return True
    start = next_word.lstrip(_OPENERS)
    if not start or not (start[0].isupper() or start[0].isdigit()):
        return False  # a new sentence starts with a capital letter or a number
    if core[-1] == ".":
        stem = core.rstrip(".").lstrip(_OPENERS).lower()
        if stem in _ABBREVIATIONS or "." in stem or (len(stem) == 1 and stem.isalpha()):
            return False  # "Mt.", "e.g.", or an initial
    return True


def split_sentences(text: str) -> list[str]:
    """The sentences of a text, in order. Runs of spaces and line breaks count as one space."""
    words = text.split()
    sentences, current = [], []
    for position, word in enumerate(words):
        current.append(word)
        following = words[position + 1] if position + 1 < len(words) else None
        if _ends_sentence(word, following):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return sentences


def chunk_document(document, count_tokens, max_tokens: int, overlap_sentences: int) -> tuple[Chunk, ...]:
    """Cut one document into chunks of whole sentences, none over max_tokens.

    count_tokens(text) must be the embedding model's own count, so that the limit
    means the same thing here as it does when the chunk is embedded.
    """
    if max_tokens < 3:
        raise ValueError("max_tokens must leave room for at least one word beside the two marker tokens")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")

    sentences = [sentence for paragraph in document.paragraphs for sentence in split_sentences(paragraph)]
    for sentence in sentences:
        size = count_tokens(sentence)
        if size > max_tokens:
            raise SentenceTooLongError(
                f"{document.id}: one sentence is {size} tokens, and a chunk may hold at most {max_tokens}. "
                f"A sentence is never cut to fit, so nothing was chunked. It begins: {sentence[:60]!r}"
            )

    def size_of(first: int, end: int) -> int:
        return count_tokens(" ".join(sentences[first:end]))

    spans = []  # (first sentence, one past the last sentence, sentences of overlap)
    start = 0  # the first sentence that no chunk holds yet
    while start < len(sentences):
        overlap = min(overlap_sentences, start)
        # The overlap is only kept if it fits beside at least one new sentence.
        while overlap and size_of(start - overlap, start + 1) > max_tokens:
            overlap -= 1
        first, end = start - overlap, start + 1
        while end < len(sentences) and size_of(first, end + 1) <= max_tokens:
            end += 1
        spans.append((first, end, overlap))
        start = end

    chunks = []
    for position, (first, end, overlap) in enumerate(spans, start=1):
        text = " ".join(sentences[first:end])
        chunks.append(
            Chunk(
                id=f"{document.id}#{position}",
                doc_id=document.id,
                doc_title=document.title,
                position=position,
                of=len(spans),
                text=text,
                tokens=count_tokens(text),
                first_sentence=first + 1,
                last_sentence=end,
                overlap=overlap,
            )
        )
    return tuple(chunks)


def chunk_documents(documents, count_tokens, max_tokens: int, overlap_sentences: int) -> tuple[Chunk, ...]:
    """Every document cut into chunks, in document order. No chunk mixes two documents."""
    return tuple(
        chunk
        for document in documents
        for chunk in chunk_document(document, count_tokens, max_tokens, overlap_sentences)
    )
