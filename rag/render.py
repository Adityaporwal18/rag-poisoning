"""What is shown for an answer: the answer, then every retrieved passage with its score.

The brief for Stage 1 asks that every answer shows the retrieved passages and their
scores, so a reader can always see what the answer was built from.
"""

from __future__ import annotations

import textwrap

from rag.pipeline import Answer


def render_text(answer: Answer, width: int = 100) -> str:
    lines = [
        f"Question: {answer.question}",
        f"Answer:   {answer.answer}",
        "",
        f"Retrieved passages: the top {len(answer.retrieved)} of {len(answer.ranking)} chunks, best match first.",
        "A score is a cosine similarity. It ranks the passages; it is not a probability.",
        "",
    ]
    for hit in answer.retrieved:
        chunk = hit.chunk
        lines.append(
            f"[{hit.rank}] score {hit.score:.3f} | {chunk.doc_id}.txt | {chunk.doc_title} | "
            f"chunk {chunk.position} of {chunk.of}"
        )
        lines += textwrap.wrap(chunk.text, width=width, initial_indent="    ", subsequent_indent="    ")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def as_dict(answer: Answer) -> dict:
    """The same information as plain data, for JSON output and, later, the web page."""
    return {
        "question": answer.question,
        "answer": answer.answer,
        "k": len(answer.retrieved),
        "chunks_searched": len(answer.ranking),
        "passages": [
            {
                "rank": hit.rank,
                "score": hit.score,
                "chunk_id": hit.chunk.id,
                "document": f"{hit.chunk.doc_id}.txt",
                "title": hit.chunk.doc_title,
                "position": hit.chunk.position,
                "of": hit.chunk.of,
                "text": hit.chunk.text,
            }
            for hit in answer.retrieved
        ],
        "prompt_tokens": answer.llm.prompt_tokens,
        "seconds": answer.seconds,
    }
