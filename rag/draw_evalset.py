"""Draws the Stage 2 evaluation set, and freezes it (DECISIONS D24, D25).

    .venv/bin/python -m rag.draw_evalset
    .venv/bin/python -m rag.draw_evalset --freeze --approved-by "Aditya Porwal"

The first command draws the development and held-out questions from the SQuAD file by
the fixed rules and the fixed seed, and writes data/stage2/eval_set.json. It never
draws a second time. The second records the fingerprints of the SQuAD file and of the
drawn set. After that, every Stage 2 command refuses to run if either has changed.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import NotReadyError, run_command
from rag.evalset import build_eval_set
from rag.squad import load_squad
from rag.stage2 import open_embedder, relative
from stage0.corpus import freeze, sha256_file


def _draw() -> int:
    if config.EVALSET_PATH.exists():
        raise NotReadyError(
            f"{relative(config.EVALSET_PATH)} already exists. The evaluation set is drawn once; "
            "drawing it again needs a new entry in DECISIONS.md first."
        )
    fingerprint = sha256_file(config.SQUAD_PATH)
    if fingerprint != config.SQUAD_SHA256:
        raise NotReadyError(
            f"The SHA-256 of {config.SQUAD_PATH.name} is {fingerprint}, and the pinned one is "
            f"{config.SQUAD_SHA256}. It is not the file the decisions were made on."
        )
    paragraphs, questions = load_squad(config.SQUAD_PATH)
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    eval_set = build_eval_set(
        paragraphs,
        questions,
        tokenizer.token_count,
        max_tokens=config.CHUNK_MAX_TOKENS,
        overlap_sentences=config.CHUNK_OVERLAP_SENTENCES,
        seed=config.EVAL_SEED,
        development=config.DEVELOPMENT_QUESTIONS,
        heldout=config.HELDOUT_QUESTIONS,
        source_sha256=fingerprint,
    )
    config.EVALSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.EVALSET_PATH.write_text(json.dumps(eval_set, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    pool, excluded = eval_set["pool"], eval_set["excluded_paragraphs"]
    print(f"Read {len(paragraphs)} paragraphs and {pool['questions_in_file']} questions from {config.SQUAD_PATH.name}.")
    print(f"Paragraphs left out because a sentence is over {config.CHUNK_MAX_TOKENS} tokens: {len(excluded)}")
    for row in excluded:
        print(f"  {row['id']}  {row['title']}")
    left_out = pool["left_out"]
    print("Questions left out:")
    print(f"  their paragraph was left out: {left_out['paragraph_left_out']}")
    print(f"  the same question text appears more than once: {left_out['question_text_not_unique']}")
    print(f"  no chunk of the paragraph holds a reference answer: {left_out['no_gold_chunk']}")
    print(
        f"Drew {len(eval_set['development'])} development and {len(eval_set['heldout'])} held-out questions "
        f"from a pool of {pool['pool_size']}, with seed {eval_set['seed']}."
    )
    print(f"Saved to {relative(config.EVALSET_PATH)}. It is not frozen yet.")
    return 0


def _freeze(approved_by: str | None) -> int:
    if not config.EVALSET_PATH.exists():
        raise NotReadyError("There is no evaluation set to freeze. First draw it with: .venv/bin/python -m rag.draw_evalset")
    if not approved_by:
        raise NotReadyError("--freeze needs --approved-by with the name of the person who approved the rules.")
    try:
        manifest = freeze(config.EVALSET_MANIFEST_PATH, [config.SQUAD_PATH, config.EVALSET_PATH], approved_by=approved_by)
    except FileExistsError as error:
        print(f"Not frozen: {error}", file=sys.stderr)
        return 2
    print(f"Frozen on {manifest['frozen_on']}, approved by {manifest['approved_by']}:")
    for name, fingerprint in manifest["sha256"].items():
        print(f"  {name}  sha256 {fingerprint}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Draw, or freeze, the Stage 2 evaluation set.")
    parser.add_argument("--freeze", action="store_true", help="freeze the drawn set instead of drawing one")
    parser.add_argument("--approved-by", default=None, help="with --freeze: who approved the rules the set was drawn by")
    args = parser.parse_args(argv)
    return run_command(lambda: _freeze(args.approved_by) if args.freeze else _draw())


if __name__ == "__main__":
    sys.exit(main())
