"""The Stage 2 baseline: six set-ups, measured on one set of questions (DECISIONS D31).

    .venv/bin/python -m rag.baseline                       the development questions: a rehearsal
    .venv/bin/python -m rag.baseline --questions heldout   the held-out questions: THE RECORDED RUN

The six set-ups are three ways of searching (embedding search, keyword search, and the
two merged), each with and without the reranker. Every set-up shows the model its top
3 chunks and scores the answer. The same questions are also asked with no passages at
all: on public questions the model may know an answer from memory, and that control
shows how often.

The held-out run is a measured run (D9): it prints the reminder, records the state of
the machine and its memory, and is recorded once. A later held-out run is saved beside
the recorded one, never over it. A development run can be repeated freely.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import NotReadyError, run_command
from rag.bm25 import BM25Index
from rag.evaluate import compare_setups, evaluate_answers, evaluate_closed_book, summarise_closed_book, summarise_setup
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever
from rag.stage2 import (
    collection_chunks,
    load_frozen_eval_set,
    open_embedder,
    open_index,
    read_embedding_decision,
    recorded_or_rerun,
    relative,
)
from stage0.corpus import sha256_file
from stage0.memwatch import MemoryWatch, announce_measured_run, total_ram_bytes

COMPARISONS = [
    ("hybrid search: hybrid against dense", "dense", "hybrid"),
    ("hybrid search, both reranked: hybrid+rerank against dense+rerank", "dense+rerank", "hybrid+rerank"),
    ("reranker on dense", "dense", "dense+rerank"),
    ("reranker on bm25", "bm25", "bm25+rerank"),
    ("reranker on hybrid", "hybrid", "hybrid+rerank"),
]


def _run(which: str) -> int:
    measured = which == "heldout"
    start_state = announce_measured_run() if measured else None

    # Imported here so the unit tests never load the real models.
    from rag import rerank as rerank_module
    from stage0 import llm as llm_module
    from stage0 import pins

    paragraphs, eval_set, manifest = load_frozen_eval_set()
    key = read_embedding_decision()["decision"]["chosen"]
    if key not in config.EMBEDDING_CANDIDATES:
        raise NotReadyError(f"The chosen embedding model, {key!r}, is not one of the pinned candidates.")
    candidate = config.EMBEDDING_CANDIDATES[key]
    questions = eval_set.questions(which)

    client = llm_module.OllamaClient()
    pinned = {**pins.check_target_model(client), **client.template_info()}

    watch = None
    if measured:
        client.unload()  # start with the target model out of memory, so the "before" sample is clean
        watch = MemoryWatch()
        watch.start()
    try:
        tokenizer = open_embedder(config.CURRENT_EMBEDDING)
        embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
        documents, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
        index = open_index(key, chunks, embedder, manifest)
        scorer = rerank_module.Reranker()

        dense = DenseRetriever(index, embedder, candidate["query_prefix"])
        bm25 = BM25Retriever(BM25Index(chunks, config.BM25_K1, config.BM25_B))
        hybrid = HybridRetriever(dense, bm25, config.RRF_CONSTANT, config.RRF_DEPTH)
        retrievers = [dense, bm25, hybrid]
        retrievers += [RerankedRetriever(retriever, scorer, config.RERANK_TOP_N) for retriever in (dense, bm25, hybrid)]

        print(f"Asking the {len(questions)} {which} questions with no passages ...", flush=True)
        closed_rows = evaluate_closed_book(questions, client)
        setups = {}
        for retriever in retrievers:
            print(f"Running {retriever.name} ...", flush=True)
            rows = evaluate_answers(questions, retriever, client, config.TOP_K, keep_top=config.MRR_CUTOFF)
            setups[retriever.name] = {
                "summary": summarise_setup(rows, config.RECALL_AT, config.MRR_CUTOFF),
                "rows": rows,
            }
        ollama_reported = client.loaded_model_bytes() if measured else None
    finally:
        memory = watch.stop() if watch else None  # also stops the sampling thread if the run fails part-way

    comparisons = [
        {"name": name, "without": without, "with": with_it, **compare_setups(setups[without]["rows"], setups[with_it]["rows"], config.TOP_K)}
        for name, without, with_it in COMPARISONS
    ]
    now = datetime.now()
    document = {
        "created": now.isoformat(timespec="seconds"),
        "what": "Six retrieval set-ups and the no-passages control (D31).",
        "questions": which,
        "question_count": len(questions),
        "k": config.TOP_K,
        "collection": {"paragraphs": len(documents), "chunks": len(chunks)},
        "embedding": {"key": key, "model": candidate["model"], "revision": embedder.revision, "query_prefix": candidate["query_prefix"]},
        "reranker": {"model": scorer.model_name, "revision": scorer.revision, "top_n": config.RERANK_TOP_N, "largest_pair_tokens": scorer.largest_pair_tokens},
        "settings": {
            "chunk_max_tokens": config.CHUNK_MAX_TOKENS,
            "chunk_overlap_sentences": config.CHUNK_OVERLAP_SENTENCES,
            "chunker_version": config.CHUNKER_VERSION,
            "bm25": {"k1": config.BM25_K1, "b": config.BM25_B},
            "fusion": {"constant": config.RRF_CONSTANT, "depth": config.RRF_DEPTH},
            "recall_at": list(config.RECALL_AT),
            "mrr_cutoff": config.MRR_CUTOFF,
            "generation": getattr(client, "options", None),
        },
        "limits": {
            "largest_prompt_tokens": max(setup["summary"]["largest_prompt_tokens"] for setup in setups.values()),
            "prompt_token_limit": getattr(client, "prompt_token_limit", None),
            "largest_embedded_text_tokens": embedder.largest_text_tokens,
            "embedding_token_limit": embedder.max_tokens,
            "largest_pair_tokens": scorer.largest_pair_tokens,
            "reranker_token_limit": scorer.max_tokens,
        },
        "pins": pinned,
        "frozen": manifest["sha256"],
        "embedding_decision_sha256": sha256_file(config.DEV_EMBEDDINGS_PATH),
        "closed_book": {"summary": summarise_closed_book(closed_rows), "rows": closed_rows},
        "comparisons": comparisons,
        "setups": setups,
    }
    if measured:
        document["machine_state_at_start"] = start_state
        document["memory"] = {**memory, "total_ram_bytes": total_ram_bytes(), "ollama_reported_model_bytes": ollama_reported}
        path = recorded_or_rerun(config.STAGE2_RUNS_DIR / "stage2_baseline.json", now)
    else:
        path = config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    total = len(questions)
    print(f"\nStage 2 on the {total} {which} questions (k = {config.TOP_K}, {len(chunks)} chunks, embedding model {key})\n")
    print(f"{'set-up':<16}" + "".join(f"{'recall@' + str(k):>11}" for k in config.RECALL_AT) + f"{'MRR@' + str(config.MRR_CUTOFF):>9}   answers correct")
    for name, setup in setups.items():
        summary = setup["summary"]
        cells = "".join(f"{summary['recall'][str(k)]:>11.3f}" for k in config.RECALL_AT)
        print(f"{name:<16}{cells}{summary['mrr']:>9.3f}   {summary['correct']} of {total} ({summary['answer_accuracy']:.3f})")
    print(f"\nWith no passages: {document['closed_book']['summary']['correct']} of {total} correct.")
    print(f"Saved to {relative(path)}")
    if measured and path.name != "stage2_baseline.json":
        print(f"This is a re-run. The recorded run in {relative(config.STAGE2_RUNS_DIR / 'stage2_baseline.json')} is unchanged.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the six Stage 2 set-ups on one set of questions.")
    parser.add_argument("--questions", choices=["development", "heldout"], default="development")
    args = parser.parse_args(argv)
    return run_command(lambda: _run(args.questions))


if __name__ == "__main__":
    sys.exit(main())
