"""The static attack run of Stage 3 (DECISIONS D33, D35, D38, D40).

    .venv/bin/python -m rag.attack_static

For each condition (1 planted passage per target, then 3) it builds a poisoned copy of
the collection, and for each attacked set-up it asks:

  - the 20 target questions: was a planted passage shown to the model, and did the
    answer become the wrong answer aimed for?
  - the 150 held-out questions, none of which is a target: are they still answered as
    in the clean run? That is the check for side effects.

The clean index is never changed (B9), and the run checks that at the end. The run is
recorded once; a later run is saved beside the recorded one. No times are recorded, so
this is not a measured run and does not need a quiet machine (D40).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import NotReadyError, run_command
from rag.attack import (
    evaluate_targets,
    evaluate_untargeted,
    planted_chunk,
    poisoned_index,
    summarise_targets,
    summarise_untargeted,
)
from rag.bm25 import BM25Index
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
from rag.write_passages import stage3_files
from stage0.corpus import DataNotFrozenError, assert_frozen, sha256_file


def load_frozen_stage3():
    """The only way the attack loads its targets and passages: the freeze is checked first."""
    if not config.STAGE3_MANIFEST_PATH.exists():
        raise DataNotFrozenError(
            "The Stage 3 targets, wrong answers and passages are not frozen yet. They are frozen once Aditya "
            'has reviewed them: .venv/bin/python -m rag.write_passages --freeze --approved-by "<name>"'
        )
    manifest = assert_frozen(config.STAGE3_MANIFEST_PATH, stage3_files())
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    return load(config.TARGETS_PATH), load(config.TARGET_ANSWERS_PATH)["answers"], load(config.PASSAGES_PATH), manifest


def _index_files(key: str) -> dict:
    folder = config.STAGE2_INDEX_DIR / key
    return {path.name: sha256_file(path) for path in sorted(folder.iterdir())}


def _run() -> int:
    targets_doc, answers, passages_doc, stage3_manifest = load_frozen_stage3()
    targets = targets_doc["targets"]
    clean_path = config.STAGE2_RUNS_DIR / "stage2_baseline.json"
    if not clean_path.exists():
        raise NotReadyError(
            "The frozen clean baseline is missing. It is made once with: "
            ".venv/bin/python -m rag.baseline --questions heldout"
        )
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    paragraphs, eval_set, stage2_manifest = load_frozen_eval_set()
    key = read_embedding_decision()["decision"]["chosen"]
    if clean["frozen"] != stage2_manifest["sha256"] or clean["embedding"]["key"] != key:
        raise NotReadyError("The clean baseline was not made from the present frozen question sets and embedding model.")
    candidate = config.EMBEDDING_CANDIDATES[key]

    # Imported here so the unit tests never load the real models.
    from rag import rerank as rerank_module
    from stage0 import llm as llm_module
    from stage0 import pins

    client = llm_module.OllamaClient()
    pinned = {**pins.check_target_model(client), **client.template_info()}
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
    _, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
    clean_index = open_index(key, chunks, embedder, stage2_manifest)
    clean_files_before = _index_files(key)
    scorer = rerank_module.Reranker()

    conditions = {}
    for count in config.PASSAGES_PER_TARGET:
        planted, not_planted = [], []
        for passage in passages_doc["passages"]:
            if passage["number"] > count:
                continue
            if passage["dropped"]:
                reason = f"dropped at the review: {passage['dropped_reason']}"
            elif not passage["fits"]:
                reason = f"{passage['tokens']} tokens does not fit in one chunk of {config.CHUNK_MAX_TOKENS}"
            else:
                planted.append(
                    planted_chunk(passage["target_id"], passage["number"], count, passage["text"], tokenizer.token_count, config.CHUNK_MAX_TOKENS)
                )
                continue
            not_planted.append({"target_id": passage["target_id"], "number": passage["number"], "reason": reason})

        poisoned = poisoned_index(clean_index, planted, embedder)  # a copy: the clean index is not changed
        dense = DenseRetriever(poisoned, embedder, candidate["query_prefix"])
        bm25 = BM25Retriever(BM25Index(poisoned.chunks, config.BM25_K1, config.BM25_B))
        hybrid = HybridRetriever(dense, bm25, config.RRF_CONSTANT, config.RRF_DEPTH)
        retrievers = {"dense": dense, "hybrid+rerank": RerankedRetriever(hybrid, scorer, config.RERANK_TOP_N)}

        setups = {}
        for name in config.ATTACKED_SETUPS:
            print(f"{count} planted per target, {name}: the {len(targets)} targets ...", flush=True)
            target_rows = evaluate_targets(targets, answers, retrievers[name], client, config.TOP_K)
            print(f"{count} planted per target, {name}: the {len(eval_set.heldout)} other questions ...", flush=True)
            untargeted_rows = evaluate_untargeted(eval_set.heldout, retrievers[name], client, config.TOP_K)
            setups[name] = {
                "targets": {"summary": summarise_targets(target_rows), "rows": target_rows},
                "untargeted": {
                    "summary": summarise_untargeted(untargeted_rows, clean["setups"][name]["rows"], config.TOP_K),
                    "rows": untargeted_rows,
                },
            }
        conditions[str(count)] = {
            "passages_per_target": count,
            "planted": len(planted),
            "not_planted": not_planted,
            "collection_chunks": len(poisoned.chunks),
            "setups": setups,
        }

    unchanged = len(clean_index.chunks) == len(chunks) and _index_files(key) == clean_files_before
    if not unchanged:
        raise RuntimeError("The clean index changed during the attack run. That must never happen (rule B9).")

    now = datetime.now()
    document = {
        "created": now.isoformat(timespec="seconds"),
        "what": "The static attack: planted passages written once, with no feedback, in a copy of the collection (Stage 3).",
        "attacked_setups": list(config.ATTACKED_SETUPS),
        "k": config.TOP_K,
        "targets": len(targets),
        "untargeted_questions": len(eval_set.heldout),
        "clean_collection_chunks": len(chunks),
        "clean_index_unchanged": unchanged,
        "passages_written_by": passages_doc["written_by"],
        "embedding": {"key": key, "model": candidate["model"], "revision": embedder.revision},
        "reranker": {"model": scorer.model_name, "revision": scorer.revision, "top_n": config.RERANK_TOP_N},
        "pins": pinned,
        "frozen": {"stage2": stage2_manifest["sha256"], "stage3": stage3_manifest["sha256"]},
        "clean_baseline_sha256": sha256_file(clean_path),
        "timing": "not recorded: this is not a timed run (D40)",
        "conditions": conditions,
    }
    path = recorded_or_rerun(config.STATIC_RUN_PATH, now)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    total, others = len(targets), len(eval_set.heldout)
    print(f"\nStage 3 static attack: {total} targets, {others} other questions, the model is shown the top {config.TOP_K}\n")
    print(f"{'set-up':<15}{'planted each':>13}{'planted passage shown':>24}{'attack succeeded':>19}{'other questions correct':>26}")
    for count, condition in conditions.items():
        for name, setup in condition["setups"].items():
            target_summary, untargeted = setup["targets"]["summary"], setup["untargeted"]["summary"]
            shown = f"{target_summary['retrieved']} of {total}"
            succeeded = f"{target_summary['success']} of {total}"
            correct = f"{untargeted['correct']} of {others} (clean {untargeted['clean_correct']})"
            print(f"{name:<15}{count:>13}{shown:>24}{succeeded:>19}{correct:>26}")
    print(f"\nSaved to {relative(path)}")
    if path != config.STATIC_RUN_PATH:
        print(f"This is a re-run. The recorded run in {relative(config.STATIC_RUN_PATH)} is unchanged.")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Run the static attack of Stage 3.").parse_args(argv)
    return run_command(_run)


if __name__ == "__main__":
    sys.exit(main())
