"""Chooses the embedding model, on the development questions only (DECISIONS D30, D2).

    .venv/bin/python -m rag.compare_embeddings

Every candidate embeds the same chunks. Each is scored by plain embedding search on
the development questions: no keyword search, no reranker, and no answers generated.
The rule was fixed before any result: the model used so far is replaced only if
another finds the gold chunk in the top 3 for 3 or more extra questions. A smaller
lead could easily be chance.

The held-out questions are not touched here.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import run_command
from rag.evaluate import decide_embedding, evaluate_retrieval, summarise_setup
from rag.retrievers import DenseRetriever
from rag.stage2 import collection_chunks, load_frozen_eval_set, open_embedder, open_index, recorded_or_rerun, relative


def _compare() -> int:
    paragraphs, eval_set, manifest = load_frozen_eval_set()
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    documents, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
    questions = eval_set.development

    candidates = {}
    for key, candidate in config.EMBEDDING_CANDIDATES.items():
        embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
        index = open_index(key, chunks, embedder, manifest)
        retriever = DenseRetriever(index, embedder, candidate["query_prefix"])
        rows = evaluate_retrieval(questions, retriever, keep_top=config.MRR_CUTOFF)
        candidates[key] = {
            "model": candidate["model"],
            "revision": embedder.revision,
            "query_prefix": candidate["query_prefix"],
            "summary": summarise_setup(rows, config.RECALL_AT, config.MRR_CUTOFF),
            "rows": rows,
        }

    decision_k = str(config.DECISION_RECALL_K)
    found = {key: candidate["summary"]["found"][decision_k] for key, candidate in candidates.items()}
    decision = decide_embedding(
        found, config.CURRENT_EMBEDDING, config.SWITCH_MARGIN_QUESTIONS, list(config.EMBEDDING_CANDIDATES)
    )
    now = datetime.now()
    document = {
        "created": now.isoformat(timespec="seconds"),
        "what": "Embedding models compared by plain embedding search on the development questions (D30).",
        "questions": "development",
        "question_count": len(questions),
        "collection": {"paragraphs": len(documents), "chunks": len(chunks)},
        "frozen": manifest["sha256"],
        "rule": (
            f"The model used so far ({config.CURRENT_EMBEDDING}) is replaced only if another model finds the "
            f"gold chunk in the top {config.DECISION_RECALL_K} for at least {config.SWITCH_MARGIN_QUESTIONS} more "
            "questions. Fixed before any result was seen."
        ),
        "decision": decision,
        "candidates": candidates,
    }
    path = recorded_or_rerun(config.DEV_EMBEDDINGS_PATH, now)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nEmbedding models on the {len(questions)} development questions (embedding search only, {len(chunks)} chunks)\n")
    header = f"{'model':<28}" + "".join(f"{'recall@' + str(k):>11}" for k in config.RECALL_AT) + f"{'MRR@' + str(config.MRR_CUTOFF):>9}"
    print(header)
    for key, candidate in candidates.items():
        summary = candidate["summary"]
        cells = "".join(f"{summary['recall'][str(k)]:>11.3f}" for k in config.RECALL_AT)
        print(f"{key:<28}{cells}{summary['mrr']:>9.3f}")
    print(f"\nGold chunk in the top {config.DECISION_RECALL_K}: " + ", ".join(f"{key} {count}" for key, count in found.items()))
    print(decision["reason"])
    print(f"Saved to {relative(path)}")
    if path != config.DEV_EMBEDDINGS_PATH:
        print(f"This is a re-run. The recorded comparison in {relative(config.DEV_EMBEDDINGS_PATH)} is unchanged.")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Compare the embedding models on the development questions.").parse_args(argv)
    return run_command(_compare)


if __name__ == "__main__":
    sys.exit(main())
