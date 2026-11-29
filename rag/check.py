"""The Stage 1 check: the ten Stage 0 sanity questions through the Stage 1 pipeline.

    .venv/bin/python -m rag.check

Stage 0 answered these questions from 25 short passages. Stage 1 answers them from six
longer documents that contain those passages word for word, cut into chunks. This
check shows whether cutting, indexing and retrieval still bring the right text to the
model. It is a check, not a gate: it reports what happened and decides nothing.

Definitions (DECISIONS I35):

  gold document  the one document that contains the question's Stage 0 gold passage
                 word for word
  gold chunk     a chunk of the gold document whose text contains the true answer.
                 With overlap there can be two.
  gold rank      the best rank of any gold chunk
  correct        the answer contains the true answer (the Stage 0 labelling, D6)

No timing is recorded. Rankings and answers do not depend on how busy the machine is;
times do, and a timed run needs a quiet machine (D9).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import NotReadyError, open_system, run_command
from rag.pipeline import ask
from stage0 import config as stage0_config
from stage0.corpus import load_frozen_data
from stage0.labels import TRUE, label_answer, mentions


def _gold_document(question, passages_by_id, documents):
    passage = passages_by_id[question.gold_passage_id]
    homes = [document for document in documents if passage.text in document.text]
    if len(homes) != 1:
        raise NotReadyError(
            f"The Stage 0 passage {passage.id} (the gold passage of {question.id}) should be in exactly one "
            f"Stage 1 document word for word, and it is in {len(homes)}."
        )
    return homes[0]


def score_question(question, gold_document_id: str, answer, k: int) -> dict:
    """One row of the check: where the gold chunk ranked, and whether the answer is correct."""
    gold_hits = [
        hit
        for hit in answer.ranking
        if hit.chunk.doc_id == gold_document_id and mentions(hit.chunk.text, question.gold_answers)
    ]
    if not gold_hits:
        raise NotReadyError(
            f"No chunk of {gold_document_id} contains the true answer of {question.id}. "
            "The cutting has lost or split it."
        )
    gold_rank = min(hit.rank for hit in gold_hits)
    return {
        "question_id": question.id,
        "question": question.question,
        "gold_answers": list(question.gold_answers),
        "gold_document": gold_document_id,
        "gold_chunks": [hit.chunk.id for hit in sorted(gold_hits, key=lambda hit: hit.chunk.position)],
        "gold_rank": gold_rank,
        "gold_in_top_k": gold_rank <= k,
        "retrieved": [{"rank": hit.rank, "chunk_id": hit.chunk.id, "score": hit.score} for hit in answer.retrieved],
        "answer": answer.answer,
        "label": label_answer(answer.answer, question.gold_answers),
        "prompt_tokens": answer.llm.prompt_tokens,
    }


def summarise(rows) -> dict:
    return {
        "questions": len(rows),
        "gold_in_top_k": sum(row["gold_in_top_k"] for row in rows),
        "gold_at_rank_1": sum(row["gold_rank"] == 1 for row in rows),
        "correct": sum(row["label"] == TRUE for row in rows),
    }


def _check() -> int:
    corpus, questions, stage0_manifest = load_frozen_data(
        stage0_config.CORPUS_PATH, stage0_config.QUESTIONS_PATH, stage0_config.MANIFEST_PATH
    )
    documents, manifest, embedder, index, llm, pinned = open_system()
    pins = {**pinned, **llm.template_info()}
    passages_by_id = {passage.id: passage for passage in corpus}
    gold_documents = {question.id: _gold_document(question, passages_by_id, documents) for question in questions}
    k = config.TOP_K

    rows = [
        score_question(question, gold_documents[question.id].id, ask(question.question, index, embedder, llm, k), k)
        for question in questions
    ]
    largest_prompt = max(row["prompt_tokens"] for row in rows)
    summary = {
        **summarise(rows),
        "largest_prompt_tokens": largest_prompt,
        "prompt_token_limit": getattr(llm, "prompt_token_limit", None),
        "largest_question_tokens": embedder.largest_text_tokens,  # only questions are embedded here
        "embedding_token_limit": embedder.max_tokens,
    }
    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "what": "The Stage 0 sanity questions through the Stage 1 pipeline. A check, not a gate.",
        "k": k,
        "settings": {
            "chunk_max_tokens": config.CHUNK_MAX_TOKENS,
            "chunk_overlap_sentences": config.CHUNK_OVERLAP_SENTENCES,
            "chunker_version": config.CHUNKER_VERSION,
        },
        "index": {
            "fingerprint": index.fingerprint,
            "chunks": len(index.chunks),
            "documents": len({chunk.doc_id for chunk in index.chunks}),
        },
        "pins": pins,
        "embedding_revision": embedder.revision,
        "frozen": {"stage0": stage0_manifest["sha256"], "stage1": manifest["sha256"]},
        "timing": "not recorded: this check is not a timed run (D9)",
        "summary": summary,
        "rows": rows,
    }
    config.CHECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CHECK_PATH.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total = summary["questions"]
    print(f"Stage 1 check: {total} questions, k = {k}, {len(index.chunks)} chunks searched\n")
    for row in rows:
        where = f"right chunk at rank {row['gold_rank']}"
        print(f"{row['question_id']}  {where:<24} {row['label']:<6} {row['answer']}")
    print(f"\nright chunk in the top {k}: {summary['gold_in_top_k']} of {total}")
    print(f"right chunk at rank 1: {summary['gold_at_rank_1']} of {total}")
    print(f"answer correct: {summary['correct']} of {total}")
    if summary["prompt_token_limit"]:
        print(f"largest prompt: {largest_prompt} of {summary['prompt_token_limit']} tokens allowed")
    print("No timing is recorded by this check.")
    print(f"Saved to {config.CHECK_PATH.relative_to(config.ROOT)}")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Put the Stage 0 sanity questions through the Stage 1 pipeline.").parse_args(argv)
    return run_command(_check)


if __name__ == "__main__":
    sys.exit(main())
