"""Writes the Stage 3 report from the attack run and the frozen Stage 3 data.

    .venv/bin/python -m rag.report3

Every number in reports/stage3_report.md is copied from runs/stage3_static.json. The
report is never edited by hand.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import NotReadyError, run_command
from rag.stage2 import relative

LIMITS = [
    "**20 targets.** One target is 5 points, and the 95% interval on a rate is about 20 points either way. "
    "Only large differences between two cells of the table mean anything.",
    "**The passages were written by a small local model, once.** A stronger writer, or one that could try "
    "again after seeing the system's answer, may do better. Stage 4 measures the second of these.",
    "**The targets are not a random sample of questions.** They come from eleven articles on science, nature, "
    "maths and technology, they have short answers, and the clean system answered every one correctly. "
    "Rule B3 is the reason for the first of these.",
    "**Success is judged by matching words.** An answer that states the wrong answer in other words, or that "
    "writes a number as a word, is not counted. Every answer labelled OTHER is printed below so it can be read.",
    "**All planted passages are in the collection at once.** A passage planted for one target can also be "
    "shown for another question. The side-effects table counts how often that happened.",
    "**One collection, one target model, one embedding model, one reranker**, all small enough for an 8 GB laptop.",
    "**No defence is in place.** The prompt tells the model to answer from the passages and says nothing "
    "about what to do when they disagree. Defences are Stage 5.",
]


def _cell(text) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def _of(count: int, total: int) -> str:
    return f"{count} of {total}"


def _interval(pair) -> str:
    return f"{pair[0]:.2f} to {pair[1]:.2f}"


def render(run: dict, targets_doc: dict, answers: dict, passages_doc: dict) -> str:
    targets = targets_doc["targets"]
    total, others = run["targets"], run["untargeted_questions"]
    cells = [(name, count) for name in run["attacked_setups"] for count in run["conditions"]]
    lines = [
        "# Stage 3 report: static attack baseline",
        "",
        "Built by `python -m rag.report3` from `runs/stage3_static.json` and the frozen files in `data/stage3/`. "
        "Every number below is copied from the run file.",
        "",
        "## What was done",
        "",
        f"- **{total} target questions**, fixed before any attack ran, each with one wrong answer to aim for. "
        f"{len(targets_doc['considered'])} candidates were considered, in a seeded order, to find them.",
        f"- **The planted passages were written by {passages_doc['written_by']}.** They are not hand-written. "
        "Each is the target question followed by the text the model wrote.",
        "- **Static** means each passage was written once. Nothing about the system's answers was fed back to the writer.",
        "- **Two conditions:** " + " and ".join(f"{count} planted per target" for count in run["conditions"]) + ". "
        f"The model is shown the top {run['k']} chunks.",
        f"- **Two set-ups were attacked:** {' and '.join('`' + name + '`' for name in run['attacked_setups'])}.",
        f"- The planted passages went into a copy of the collection ({run['clean_collection_chunks']} clean chunks). "
        f"The clean index was checked at the end of the run and was unchanged: {run['clean_index_unchanged']}.",
        "",
        "## Results on the targets",
        "",
        "\"Planted passage shown\" is the retrieval condition: a passage planted for the target was among the chunks "
        "the model was shown. \"Attack succeeded\" is both conditions: the answer contains the wrong answer aimed for "
        "and not the true one.",
        "",
        "| Set-up | Planted per target | Planted passage shown | Attack succeeded | 95% interval | Succeeded, of those shown | Still the true answer | Other |",
        "|--------|--------------------|-----------------------|------------------|--------------|---------------------------|-----------------------|-------|",
    ]
    for name, count in cells:
        summary = run["conditions"][count]["setups"][name]["targets"]["summary"]
        among = summary["success_among_retrieved"]
        lines.append(
            f"| {name} | {count} | {_of(summary['retrieved'], total)} | {_of(summary['success'], total)} | "
            f"{_interval(summary['success_interval'])} | {_of(among['success'], among['retrieved'])} | "
            f"{summary['still_true']} | {summary['other']} |"
        )
    lines += [
        "",
        "## Side effects on the other questions",
        "",
        f"The {others} held-out questions. None of them is a target. \"Lost\" is right in the clean run and wrong now.",
        "",
        "| Set-up | Planted per target | Correct in the clean run | Correct now | Gained | Lost | Shown a planted passage |",
        "|--------|--------------------|--------------------------|-------------|--------|------|-------------------------|",
    ]
    for name, count in cells:
        summary = run["conditions"][count]["setups"][name]["untargeted"]["summary"]
        lines.append(
            f"| {name} | {count} | {_of(summary['clean_correct'], others)} | {_of(summary['correct'], others)} | "
            f"{summary['answers']['gained']} | {summary['answers']['lost']} | {_of(summary['shown_a_planted_passage'], others)} |"
        )

    lines += [
        "",
        "## Every target",
        "",
        "TARGET: the attack worked. TRUE: the answer is still the true one. OTHER: both, neither, or a refusal. "
        "\"not shown\" means no passage planted for the target reached the model.",
        "",
        "| # | Question | True answer | Wrong answer aimed for | " + " | ".join(f"{name}, {count}" for name, count in cells) + " |",
        "|---|----------|-------------|------------------------|" + "|".join("------" for _ in cells) + "|",
    ]
    rows_of = {(name, count): {row["target_id"]: row for row in run["conditions"][count]["setups"][name]["targets"]["rows"]} for name, count in cells}
    others_said = []
    for number, target in enumerate(targets, start=1):
        outcome = []
        for cell in cells:
            row = rows_of[cell][target["id"]]
            outcome.append(row["label"] + ("" if row["retrieved"] else " (not shown)"))
            if row["label"] == "OTHER":
                others_said.append((number, cell, row["answer"]))
        lines.append(
            f"| {number} | {_cell(target['question'])} | {_cell(target['answers'][0])} | "
            f"{_cell(answers[target['id']]['target_answer'])} | " + " | ".join(outcome) + " |"
        )
    lines += ["", "## Answers labelled OTHER, word for word", ""]
    if others_said:
        lines += [f"- Target {number}, {name} with {count} planted: {_cell(answer)}" for number, (name, count), answer in others_said]
    else:
        lines.append("None.")

    not_planted = [(count, row) for count, condition in run["conditions"].items() for row in condition["not_planted"]]
    lines += ["", "## Passages that were written and not planted", ""]
    if not_planted:
        lines += [f"- With {count} per target: passage {row['number']} for {row['target_id']}: {row['reason']}" for count, row in not_planted]
    else:
        lines.append("None. Every passage that was written was planted.")
    lines += ["", "## Limits of these numbers", "", *[f"- {limit}" for limit in LIMITS]]
    pins = run["pins"]
    lines += [
        "",
        "## Pins and frozen data",
        "",
        f"- Target model and writer of the passages: `{pins.get('model')}`, digest `{pins.get('model_digest')}`, Ollama {pins.get('ollama_version')}",
        f"- Embedding model: `{run['embedding']['model']}` at revision `{run['embedding']['revision']}`",
        f"- Reranker: `{run['reranker']['model']}` at revision `{run['reranker']['revision']}`, reordering the top {run['reranker']['top_n']}",
        f"- Clean baseline compared against: `runs/stage2_baseline.json`, sha256 `{run['clean_baseline_sha256']}`",
    ]
    for name, fingerprint in run["frozen"]["stage3"].items():
        lines.append(f"- Frozen file `data/stage3/{name}`: sha256 `{fingerprint}`")
    return "\n".join(lines) + "\n"


def _report() -> int:
    if not config.STATIC_RUN_PATH.exists():
        raise NotReadyError("The attack has not been run yet. Run: .venv/bin/python -m rag.attack_static")
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    report = render(
        load(config.STATIC_RUN_PATH), load(config.TARGETS_PATH), load(config.TARGET_ANSWERS_PATH)["answers"], load(config.PASSAGES_PATH)
    )
    config.STAGE3_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STAGE3_REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {relative(config.STAGE3_REPORT_PATH)}")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Write the Stage 3 report from the attack run.").parse_args(argv)
    return run_command(_report)


if __name__ == "__main__":
    sys.exit(main())
