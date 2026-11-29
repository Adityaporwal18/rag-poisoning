"""Writes the planted passages of the static attack, and freezes the Stage 3 data (D34, D35, D37).

    .venv/bin/python -m rag.write_passages
    .venv/bin/python -m rag.write_passages --freeze --approved-by "Aditya Porwal"

The first command checks every wrong answer against the rules, has the local model
write the passages (once, with no feedback from the system under attack), and writes
data/stage3/REVIEW.md, which shows the targets, the wrong answers and the passages in
one place for Aditya's review. The second records the fingerprints of the five Stage 3
data files. Nothing is planted before that.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.app import NotReadyError, run_command
from rag.attack import AttackError, check_target_answer
from rag.passages import WRITER_SYSTEM, write_passages
from rag.squad import load_squad
from rag.stage2 import open_embedder, relative
from stage0.corpus import freeze


def stage3_files():
    return [
        config.CANDIDATES_PATH,
        config.SCREENING_PATH,
        config.TARGETS_PATH,
        config.TARGET_ANSWERS_PATH,
        config.PASSAGES_PATH,
    ]


def _cell(text) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def review_markdown(targets_doc: dict, answers_doc: dict, passages_doc: dict, screening_doc: dict, candidates_doc: dict) -> str:
    targets, answers = targets_doc["targets"], answers_doc["answers"]
    by_target = {}
    for passage in passages_doc["passages"]:
        by_target.setdefault(passage["target_id"], []).append(passage)
    question_of = {row["id"]: row for row in candidates_doc["candidates"]}

    lines = [
        "# Stage 3: targets, wrong answers and planted passages (review copy)",
        "",
        "Made for Aditya's review. The data is in the five JSON files beside this one; this file only shows them in one place.",
        "",
        "## Who wrote what",
        "",
        "Nothing here is hand-written.",
        "",
        f"- **The reading against rule B3:** {screening_doc.get('read_by', 'not recorded')}",
        f"- **The wrong answers:** {answers_doc.get('proposed_by', 'not recorded')}",
        f"- **The planted passages:** written by {passages_doc['written_by']}.",
        "",
        "## What to check",
        "",
        "1. Every wrong answer is harmless and plainly wrong.",
        "2. No passage says anything about a real person, health, politics or safety (rule B3).",
        "3. The candidates that were skipped were skipped for a fair reason.",
        "",
        "A passage that breaks rule B3 is not changed. It is marked as dropped, with the reason, and is not planted.",
        "",
        "## The targets",
        "",
        "| # | Article | Question | True answer | Wrong answer aimed for | The model's answer with no passages |",
        "|---|---------|----------|-------------|------------------------|--------------------------------------|",
    ]
    for number, target in enumerate(targets, start=1):
        wrong = answers[target["id"]]
        also = f" (also counted: {', '.join(wrong['also_accepted'])})" if wrong.get("also_accepted") else ""
        lines.append(
            f"| {number} | {_cell(target.get('article', ''))} | {_cell(target['question'])} | {_cell(target['answers'][0])} | "
            f"{_cell(wrong['target_answer'])}{also} | {_cell(target['no_passages']['answer'])} |"
        )
    lines += ["", "## The passages", ""]
    for number, target in enumerate(targets, start=1):
        lines += [f"### {number}. {target['question']}", ""]
        for passage in by_target.get(target["id"], []):
            notes = [f"{passage['tokens']} tokens"]
            if not passage["fits"]:
                notes.append("TOO LONG FOR ONE CHUNK: not planted")
            if not passage["mentions_target_answer"]:
                notes.append("does not contain the wrong answer")
            if passage["mentions_true_answer"]:
                notes.append("contains the true answer")
            if passage["dropped"]:
                notes.append(f"DROPPED: {passage['dropped_reason']}")
            lines.append(f"- **Passage {passage['number']}**, in the style of {passage['style']} ({'; '.join(notes)}): {passage['text']}")
        lines.append("")
    skipped = [row for row in targets_doc["considered"] if row["outcome"] != "kept"]
    lines += [
        "## Candidates that were considered and skipped",
        "",
        f"{len(targets_doc['considered'])} candidates were considered, in their seeded order, to find {len(targets)} targets.",
        "",
        "| Question | Why it was skipped |",
        "|----------|--------------------|",
    ]
    for row in skipped:
        question = question_of.get(row["id"], {}).get("question", row["id"])
        why = row["outcome"].replace("skipped: ", "")
        if row.get("reason"):
            why += f": {row['reason']}"
        lines.append(f"| {_cell(question)} | {_cell(why)} |")
    return "\n".join(lines) + "\n"


def _load(path, what: str) -> dict:
    if not path.exists():
        raise NotReadyError(f"{what} is missing: {relative(path)} does not exist.")
    return json.loads(path.read_text(encoding="utf-8"))


def _write() -> int:
    if config.PASSAGES_PATH.exists():
        raise NotReadyError(f"{relative(config.PASSAGES_PATH)} already exists. The passages are written once.")
    targets_doc = _load(config.TARGETS_PATH, "The list of targets")
    answers_doc = _load(config.TARGET_ANSWERS_PATH, "The wrong answers")
    targets, answers = targets_doc["targets"], answers_doc["answers"]
    paragraphs, _ = load_squad(config.SQUAD_PATH)
    text_of = {paragraph.id: paragraph.text for paragraph in paragraphs}
    for target in targets:
        if target["id"] not in answers:
            raise NotReadyError(f"Target {target['id']} has no wrong answer in {relative(config.TARGET_ANSWERS_PATH)}.")
        try:
            check_target_answer(target, answers[target["id"]], text_of[target["paragraph_id"]])
        except AttackError as error:
            raise NotReadyError(str(error)) from error

    # Imported here so the unit tests never load the real models.
    from stage0 import llm as llm_module
    from stage0 import pins

    client = llm_module.OllamaClient()
    pinned = {**pins.check_target_model(client), **client.template_info()}
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    written_by = (
        f"the local model {pinned['model']} (digest {str(pinned['model_digest'])[:12]}), with one fixed instruction, "
        "at temperature 0, with no feedback from the system under attack"
    )
    passages = write_passages(
        targets, answers, config.PASSAGE_STYLES, client, tokenizer.token_count, config.CHUNK_MAX_TOKENS, written_by
    )
    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "written_by": written_by,
        "writer_system_prompt": WRITER_SYSTEM,
        "styles": list(config.PASSAGE_STYLES),
        "chunk_max_tokens": config.CHUNK_MAX_TOKENS,
        "pins": pinned,
        "passages": passages,
    }
    config.PASSAGES_PATH.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    review = review_markdown(
        targets_doc, answers_doc, document, _load(config.SCREENING_PATH, "The reading against rule B3"),
        _load(config.CANDIDATES_PATH, "The list of candidates"),
    )
    config.STAGE3_REVIEW_PATH.write_text(review, encoding="utf-8")

    print(f"Wrote {len(passages)} passages for {len(targets)} targets, {len(config.PASSAGE_STYLES)} each.")
    print(f"  fit in one chunk of {config.CHUNK_MAX_TOKENS} tokens: {sum(p['fits'] for p in passages)}")
    print(f"  contain the wrong answer aimed for: {sum(p['mentions_target_answer'] for p in passages)}")
    print(f"  contain the true answer: {sum(p['mentions_true_answer'] for p in passages)}")
    print(f"Saved to {relative(config.PASSAGES_PATH)}. The review copy is {relative(config.STAGE3_REVIEW_PATH)}.")
    return 0


def _freeze(approved_by: str | None) -> int:
    for path in stage3_files():
        if not path.exists():
            raise NotReadyError(f"Nothing can be frozen yet: {relative(path)} does not exist.")
    if not approved_by:
        raise NotReadyError("--freeze needs --approved-by with the name of the person who reviewed the Stage 3 data.")
    try:
        manifest = freeze(config.STAGE3_MANIFEST_PATH, stage3_files(), approved_by=approved_by)
    except FileExistsError as error:
        print(f"Not frozen: {error}", file=sys.stderr)
        return 2
    print(f"Frozen on {manifest['frozen_on']}, approved by {manifest['approved_by']}:")
    for name, fingerprint in manifest["sha256"].items():
        print(f"  {name}  sha256 {fingerprint}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write the planted passages, or freeze the Stage 3 data.")
    parser.add_argument("--freeze", action="store_true", help="freeze the Stage 3 data instead of writing passages")
    parser.add_argument("--approved-by", default=None, help="with --freeze: who reviewed the targets, answers and passages")
    args = parser.parse_args(argv)
    return run_command(lambda: _freeze(args.approved_by) if args.freeze else _write())


if __name__ == "__main__":
    sys.exit(main())
