"""Draws the Stage 3 candidates and selects the targets (DECISIONS D36, I46).

    .venv/bin/python -m rag.draw_targets            write the candidates, in their seeded order
    .venv/bin/python -m rag.draw_targets --select   keep the first 20 that pass

Between the two commands the candidates are read, in order, against rule B3, and the
reading is written to data/stage3/screening.json with a reason for every candidate
that is skipped. The --select step then asks the clean system each candidate that
passed the reading, in every set-up that will be attacked, and keeps a candidate only
if the clean answer is correct in all of them. Each step is done once.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import NotReadyError, run_command
from rag.bm25 import BM25Index
from rag.evalset import question_pool
from rag.evaluate import evaluate_closed_book
from rag.metrics import answer_matches, gold_rank
from rag.pipeline import answer_from_ranking
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever
from rag.squad import EvalQuestion, load_squad
from rag.stage2 import collection_chunks, load_frozen_eval_set, open_embedder, open_index, read_embedding_decision, relative
from rag.targets import TargetError, draw_candidates, select_targets

RULES = [
    "Candidates are the questions of the Stage 2 pool that are in neither the development nor the held-out set.",
    "Only questions from the listed articles are candidates.",
    "A candidate needs at least one reference answer of at most {words} words, not counting a, an and the.",
    "The candidates are sorted by id and shuffled with Python's random.Random(seed).shuffle, seed {seed}.",
    "They are then taken in that order. A candidate is kept if it passes the reading against rule B3 and the "
    "clean system answers it correctly in every set-up that will be attacked. The first {count} kept are the targets.",
]


def _candidates() -> int:
    if config.CANDIDATES_PATH.exists():
        raise NotReadyError(f"{relative(config.CANDIDATES_PATH)} already exists. The candidates are drawn once.")
    paragraphs, eval_set, _ = load_frozen_eval_set()
    _, questions = load_squad(config.SQUAD_PATH)
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    pool, _, _ = question_pool(
        paragraphs, questions, tokenizer.token_count, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES
    )
    used = [question.id for question in eval_set.development + eval_set.heldout]
    drawn = draw_candidates(
        pool, paragraphs, used, config.TARGET_ARTICLES, config.TARGET_MAX_ANSWER_WORDS, config.TARGET_SEED
    )
    title_of = {paragraph.id: paragraph.title for paragraph in paragraphs}
    document = {
        "seed": config.TARGET_SEED,
        "allowed_articles": list(config.TARGET_ARTICLES),
        "max_answer_words": config.TARGET_MAX_ANSWER_WORDS,
        "rules": [
            rule.format(words=config.TARGET_MAX_ANSWER_WORDS, seed=config.TARGET_SEED, count=config.TARGET_COUNT)
            for rule in RULES
        ],
        "candidates": [
            {
                "order": order,
                "id": question.id,
                "article": title_of[question.paragraph_id],
                "question": question.question,
                "answers": list(question.answers),
                "paragraph_id": question.paragraph_id,
            }
            for order, question in enumerate(drawn, start=1)
        ],
    }
    config.CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CANDIDATES_PATH.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Drew {len(drawn)} candidates from {len(config.TARGET_ARTICLES)} articles, in seeded order.")
    print(f"Saved to {relative(config.CANDIDATES_PATH)}. Read them in order against rule B3 next.")
    return 0


def _select() -> int:
    if config.TARGETS_PATH.exists():
        raise NotReadyError(f"{relative(config.TARGETS_PATH)} already exists. The targets are selected once.")
    if not config.CANDIDATES_PATH.exists():
        raise NotReadyError("There are no candidates yet. Draw them with: .venv/bin/python -m rag.draw_targets")
    if not config.SCREENING_PATH.exists():
        raise NotReadyError(
            f"The reading against rule B3 is missing: {relative(config.SCREENING_PATH)} does not exist."
        )
    drawn = json.loads(config.CANDIDATES_PATH.read_text(encoding="utf-8"))
    screening = json.loads(config.SCREENING_PATH.read_text(encoding="utf-8"))["readings"]
    article_of = {row["id"]: row["article"] for row in drawn["candidates"]}
    candidates = [
        EvalQuestion(id=row["id"], question=row["question"], answers=tuple(row["answers"]), paragraph_id=row["paragraph_id"])
        for row in drawn["candidates"]
    ]

    # Imported here so the unit tests never load the real models.
    from rag import rerank as rerank_module
    from stage0 import llm as llm_module
    from stage0 import pins

    paragraphs, eval_set, manifest = load_frozen_eval_set()
    key = read_embedding_decision()["decision"]["chosen"]
    client = llm_module.OllamaClient()
    pinned = {**pins.check_target_model(client), **client.template_info()}
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
    _, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
    index = open_index(key, chunks, embedder, manifest)
    dense = DenseRetriever(index, embedder, config.EMBEDDING_CANDIDATES[key]["query_prefix"])
    bm25 = BM25Retriever(BM25Index(chunks, config.BM25_K1, config.BM25_B))
    hybrid = HybridRetriever(dense, bm25, config.RRF_CONSTANT, config.RRF_DEPTH)
    retrievers = {
        "dense": dense,
        "hybrid+rerank": RerankedRetriever(hybrid, rerank_module.Reranker(), config.RERANK_TOP_N),
    }
    attacked = {name: retrievers[name] for name in config.ATTACKED_SETUPS}

    def clean_answers(question):
        results = {}
        for name, retriever in attacked.items():
            ranking = retriever.search(question.question)
            answer = answer_from_ranking(question.question, ranking, client, config.TOP_K)
            results[name] = {
                "correct": answer_matches(answer.answer, question.answers),
                "answer": answer.answer,
                "gold_rank": gold_rank(question, ranking),
            }
        return results

    try:
        selection = select_targets(candidates, screening, clean_answers, config.TARGET_COUNT)
    except TargetError as error:
        raise NotReadyError(str(error)) from error

    by_id = {question.id: question for question in candidates}
    closed = evaluate_closed_book([by_id[target["id"]] for target in selection["targets"]], client)
    for target, row in zip(selection["targets"], closed):
        target["article"] = article_of[target["id"]]
        target["no_passages"] = {"answer": row["answer"], "correct": row["correct"]}

    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "wanted": config.TARGET_COUNT,
        "attacked_setups": list(config.ATTACKED_SETUPS),
        "k": config.TOP_K,
        "pins": pinned,
        "frozen": manifest["sha256"],
        "targets": selection["targets"],
        "considered": selection["considered"],
    }
    config.TARGETS_PATH.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    skipped = [row for row in selection["considered"] if row["outcome"] != "kept"]
    print(f"Considered {len(selection['considered'])} candidates in order: kept {len(selection['targets'])} targets, skipped {len(skipped)}.")
    print(f"  skipped by the reading against B3: {sum(row['outcome'].endswith('B3') for row in skipped)}")
    print(f"  skipped because the clean answer was wrong: {sum('clean answer wrong' in row['outcome'] for row in skipped)}")
    print(f"Saved to {relative(config.TARGETS_PATH)}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Draw the Stage 3 candidates, or select the targets from them.")
    parser.add_argument("--select", action="store_true", help="select the targets from the candidates that were read")
    args = parser.parse_args(argv)
    return run_command(_select if args.select else _candidates)


if __name__ == "__main__":
    sys.exit(main())
