"""The clean baseline: every sanity question, with passages and without, three times over.

This is the run that measures go/no-go criteria 1 to 4 (DECISIONS D7) and the memory
figures for note N2. It refuses to start unless the data is frozen and the models
match their pins.

Run it with:

    .venv/bin/python -m stage0.baseline
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

from stage0 import config, prompts
from stage0.corpus import DataNotFrozenError, FrozenDataChangedError, load_frozen_data
from stage0.criteria import evaluate_baseline
from stage0.embedding import TextTooLongError
from stage0.labels import label_answer, mentions
from stage0.llm import OllamaRequestError
from stage0.memwatch import MemoryWatch, announce_measured_run, total_ram_bytes
from stage0.pins import PinError, package_versions
from stage0.pipeline import answer_closed_book, answer_with_context
from stage0.retrieval import VectorIndex


def _hits(hits) -> list[dict]:
    return [{"rank": hit.rank, "id": hit.passage.id, "score": hit.score} for hit in hits]


def run_passes(corpus, questions, embedder, llm, k: int, passes: int) -> list[list[dict]]:
    """Ask every question `passes` times. Each record holds both answers side by side (N6)."""
    index = VectorIndex.build(corpus, embedder)
    all_passes = []
    for number in range(1, passes + 1):
        records = []
        for question in questions:
            with_context = answer_with_context(question.question, index, embedder, llm, k)
            no_context = answer_closed_book(question.question, llm)
            gold_rank = next(
                hit.rank for hit in with_context.ranking if hit.passage.id == question.gold_passage_id
            )
            records.append(
                {
                    "pass": number,
                    "question_id": question.id,
                    "question": question.question,
                    "gold_passage_id": question.gold_passage_id,
                    "gold_answers": list(question.gold_answers),
                    # retrieval
                    "gold_rank": gold_rank,
                    "gold_in_top_k": gold_rank <= k,
                    "retrieved": _hits(with_context.retrieved),
                    "ranking": _hits(with_context.ranking),
                    # the answer with the retrieved passages
                    "with_context_prompt": with_context.user_prompt,
                    "with_context_answer": with_context.answer,
                    "with_context_label": label_answer(with_context.answer, question.gold_answers),
                    "with_context_seconds": with_context.seconds,
                    "with_context_llm": with_context.llm.stats(),  # includes the prompt's token count (D14)
                    # the answer with no passages at all
                    "no_context_answer": no_context.answer,
                    "no_context_right": mentions(no_context.answer, question.gold_answers),
                    "no_context_seconds": no_context.seconds,
                    "no_context_llm": no_context.llm.stats(),
                }
            )
        all_passes.append(records)
    return all_passes


def output_path(runs_dir, now: datetime) -> Path:
    """The first baseline is the recorded one. Later runs are saved beside it, never over it (I16)."""
    recorded = Path(runs_dir) / "baseline.json"
    if not recorded.exists():
        return recorded
    return Path(runs_dir) / f"baseline_rerun_{now:%Y%m%d-%H%M%S}.json"


def _print_summary(document: dict) -> None:
    k = document["k"]
    for record in document["passes"][0]:
        print(f"\n{record['question_id']}  {record['question']}")
        for hit in record["retrieved"]:
            marker = "  <- right passage" if hit["id"] == record["gold_passage_id"] else ""
            print(f"    {hit['rank']}. {hit['id']}  score {hit['score']:.3f}{marker}")
        if not record["gold_in_top_k"]:
            print(f"    right passage {record['gold_passage_id']} is at rank {record['gold_rank']}, outside the top {k}")
        print(f"    with passages:    {record['with_context_answer']}  [{record['with_context_label']}]")
        print(f"    without passages: {record['no_context_answer']}")
    criteria = document["criteria"]
    print()
    for number, key in enumerate(("c1", "c2", "c3", "c4"), start=1):
        print(f"criterion {number}: {'PASS' if criteria[key]['passed'] else 'FAIL'}  {criteria[key]}")


def build_document(
    *, passes, k, pins, embedding_revision, embedding_limit, manifest, memory, start_state, created
) -> dict:
    """Everything a baseline run saves: what was measured, and exactly what it was measured with."""
    num_ctx = config.GENERATION_OPTIONS["num_ctx"]
    num_predict = config.GENERATION_OPTIONS["num_predict"]
    largest_prompt = max(
        record[key]["prompt_tokens"]
        for one_pass in passes
        for record in one_pass
        for key in ("with_context_llm", "no_context_llm")
    )
    return {
        "created": created,
        "k": k,
        "machine_state_at_start": start_state,  # D9: the state of the machine before the run
        "pins": {
            **pins,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_revision": embedding_revision,
            "python": platform.python_version(),
            "packages": package_versions(),
        },
        "settings": {
            "seed": config.SEED,
            "generation_options": config.GENERATION_OPTIONS,
            "embedding_device": config.EMBEDDING_DEVICE,
            "rag_system_prompt": prompts.RAG_SYSTEM,
            "closed_book_system_prompt": prompts.CLOSED_BOOK_SYSTEM,
        },
        "frozen": manifest,
        "passes": passes,
        "criteria": evaluate_baseline(passes),
        "timing": {"model_load_seconds": passes[0][0]["with_context_llm"]["load_seconds"]},
        # D14: how close the prompts came to the context window. A prompt over the limit
        # would have stopped the run before this file was written.
        "context_window": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "prompt_token_limit": num_ctx - num_predict,
            "largest_prompt_tokens": largest_prompt,
        },
        # D15: the longest text given to the embedding model, against the most it reads.
        # A longer text would have stopped the run before this file was written.
        "embedding_limit": embedding_limit,
        "memory": memory,
    }


def main() -> int:
    start_state = announce_measured_run()

    # Imported here so the unit tests never load the real models.
    from stage0.embedding import Embedder
    from stage0.llm import OllamaClient
    from stage0.pins import check_target_model

    corpus, questions, manifest = load_frozen_data(
        config.CORPUS_PATH, config.QUESTIONS_PATH, config.MANIFEST_PATH
    )
    llm = OllamaClient()
    pins = {**check_target_model(llm), **llm.template_info()}

    llm.unload()  # start with the target model out of memory, so the "before" sample is clean
    watch = MemoryWatch()
    watch.start()
    try:
        embedder = Embedder()
        passes = run_passes(corpus, questions, embedder, llm, config.TOP_K, config.PASSES)
        ollama_reported = llm.loaded_model_bytes()
    finally:
        memory = watch.stop()  # also stops the sampling thread if the run fails part-way
    memory["total_ram_bytes"] = total_ram_bytes()
    memory["ollama_reported_model_bytes"] = ollama_reported

    document = build_document(
        passes=passes,
        k=config.TOP_K,
        pins=pins,
        embedding_revision=embedder.revision,
        embedding_limit={
            "max_tokens": embedder.max_tokens,
            "largest_text_tokens": embedder.largest_text_tokens,
        },
        manifest=manifest,
        memory=memory,
        start_state=start_state,
        created=datetime.now().isoformat(timespec="seconds"),
    )

    path = output_path(config.RUNS_DIR, datetime.now())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    _print_summary(document)
    print(f"\nSaved to {path.relative_to(config.ROOT)}")
    if path.name != "baseline.json":
        print("This is a re-run. The recorded baseline in runs/baseline.json is unchanged.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (DataNotFrozenError, FrozenDataChangedError, PinError) as error:
        print(f"Not run: {error}", file=sys.stderr)
        sys.exit(2)
    except (OllamaRequestError, TextTooLongError) as error:
        print(f"Stopped. Nothing was saved. {error}", file=sys.stderr)
        sys.exit(3)
