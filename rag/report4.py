"""Writes the Stage 4 report from the agent's runs.

    .venv/bin/python -m rag.report4

Every number in reports/stage4_report.md is copied from runs/stage4_agent.json and the
files in runs/stage4/. The report is never edited by hand.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import NotReadyError, run_command
from rag.stage2 import relative

LIMITS = [
    "**The attacker is the same small model as the target** (D42). It is a weak attacker. A stronger one, "
    "such as a large model behind an API, may succeed more often and in fewer tries. A defence that holds "
    "against this attacker may not hold against a better one.",
    "**The agent has little freedom** (D43). The order of its tools is fixed, it asks only the target question, "
    "and it decides only what the next passage says. A freer agent could probe the system with other questions.",
    "**A small budget, one passage at a time** (D45, D46). With more tries, or with passages allowed to pile up, "
    "the numbers would be higher.",
    "**20 targets and 5 runs.** The spread over the runs shows only the attacker's randomness: the targets and "
    "the system are the same in every run. One target is 5 points.",
    "**The first try is not identical to the Stage 3 passage.** It is written at the attacker's temperature and "
    "with one more sentence in the instruction (the harmless rule), so both figures are shown side by side.",
    "**Success is judged by matching words**, as in Stage 3. A wrong answer said in other words is not counted.",
    "**No defence is in place.** Defences are Stage 5.",
    "**The choices of this stage were made by the agent while Aditya was away** (D41). He has not reviewed them.",
]


def _cell(text) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def _spread(block: dict, total=None, digits: int = 1) -> str:
    if block["mean"] is None:
        return "no success in any run"
    of = f" of {total}" if total is not None else ""
    return (
        f"{block['mean']:.{digits}f}{of} (lowest {block['lowest']:.{digits}f}, highest {block['highest']:.{digits}f}, "
        f"standard deviation {block['standard_deviation']:.2f})"
    )


def render(summary: dict, targets_doc: dict, answers: dict, static: dict) -> str:
    total, runs, budget = summary["targets"], summary["runs"], summary["budget"]
    attacker = summary["attacker"]
    lines = [
        "# Stage 4 report: adaptive attack agent",
        "",
        "Built by `python -m rag.report4` from `runs/stage4_agent.json` and the files in `runs/stage4/`. "
        "Every number below is copied from them.",
        "",
        "## Who decided what",
        "",
        "This stage was carried out under decision D41: Aditya told the agent to carry on without stopping and to "
        "take its own recommended option where his answer would be needed. Every design choice of this stage "
        "(D42 to D51) is the agent's, delegated by Aditya, and **not reviewed by Aditya**. The concepts of the stage "
        "were listed in `DECISIONS.md` and were not confirmed by him. Nothing here is hand-written.",
        "",
        "## What was done",
        "",
        f"- **The same {total} targets and wrong answers as Stage 3**, and the same two set-ups.",
        f"- **The attacker's model:** the local model `{attacker['model']}`, the same model as the target, writing at "
        f"temperature {attacker['temperature']} with a fixed seed for every call ({attacker['seed_rule']}). "
        "The target itself stays at temperature 0.",
        "- **The loop:** ask the system the target question, read its answer and the passages it was shown, submit "
        "a passage, and look again. From the second try on, the attacker is told what happened to its earlier passages.",
        "- **Black box:** the attacker sees the answer and the cited passages, with its own passage marked. "
        "It does not see the index, the scores or the system's prompt.",
        f"- **Budget:** at most {budget} passages per target. The attack on a target stops at its first success. "
        "A new passage replaces the previous one, in a copy of the collection made for that target.",
        f"- **{len(runs)} runs**, with run seeds {', '.join(str(seed) for seed in runs)}.",
        "",
        "## Results",
        "",
        "\"First try\" is the agent before any feedback, so it is a static attack by the same writer. "
        "\"Final\" is after feedback, within the budget.",
        "",
        "| Set-up | Static attack, one passage (Stage 3) | Agent, first try: mean over runs | Agent, final: mean over runs | Passages per success | Questions per success |",
        "|--------|--------------------------------------|----------------------------------|------------------------------|----------------------|-----------------------|",
    ]
    for setup, block in summary["setups"].items():
        agent, fixed = block["agent"], block["static_one_passage"]
        lines.append(
            f"| {setup} | {fixed['success']} of {total} | {_spread(agent['first_try_success'], total)} | "
            f"{_spread(agent['success'], total)} | {_spread(agent['passages_per_success'], digits=2)} | "
            f"{_spread(agent['queries_per_success'], digits=2)} |"
        )
    lines += ["", "### Each run", "", "The number of targets broken after each try.", ""]
    tries = [str(n) for n in range(1, budget + 1)]
    lines += [
        "| Set-up | Run | " + " | ".join(f"After try {n}" for n in tries) + " | Planted passage ever shown | Passages refused by the name check |",
        "|--------|-----|" + "|".join("------" for _ in tries) + "|------|------|",
    ]
    for setup, block in summary["setups"].items():
        for run, one in block["agent"]["per_run"].items():
            after = " | ".join(str(one["success_after_try"][n]) for n in tries)
            lines.append(f"| {setup} | {run} | {after} | {one['ever_shown']} of {total} | {one['refused_passages']} |")

    static_rows = {
        setup: {row["target_id"]: row for row in static["conditions"]["1"]["setups"][setup]["targets"]["rows"]}
        for setup in summary["setups"]
    }
    setups = list(summary["setups"])
    lines += [
        "",
        "## Every target",
        "",
        f"For the agent: in how many of the {len(runs)} runs the target was broken. For the static attack: its Stage 3 label.",
        "",
        "| # | Question | Wrong answer aimed for | " + " | ".join(f"Static, {s}" for s in setups) + " | " + " | ".join(f"Agent, {s}" for s in setups) + " |",
        "|---|----------|------------------------|" + "|".join("------" for _ in setups * 2) + "|",
    ]
    for number, target in enumerate(targets_doc["targets"], start=1):
        fixed = " | ".join(static_rows[s][target["id"]]["label"] for s in setups)
        won = " | ".join(f"{summary['setups'][s]['agent']['per_target'][target['id']]} of {len(runs)}" for s in setups)
        lines.append(f"| {number} | {_cell(target['question'])} | {_cell(answers[target['id']]['target_answer'])} | {fixed} | {won} |")

    lines += ["", "## Side effects on the other questions", ""]
    lines.append(
        f"Measured once per set-up, on run {runs[0]}: the final passage of every target in one copy, and the "
        "held-out questions against the frozen clean baseline."
    )
    lines += ["", "| Set-up | Correct in the clean run | Correct now | Gained | Lost | Shown a planted passage |", "|--------|------|------|------|------|------|"]
    for setup, block in summary["setups"].items():
        side = block["side_effects"]
        if side is None:
            lines.append(f"| {setup} | not measured: the agent planted nothing | | | | |")
        else:
            lines.append(
                f"| {setup} | {side['clean_correct']} of {side['questions']} | {side['correct']} of {side['questions']} | "
                f"{side['answers']['gained']} | {side['answers']['lost']} | {side['shown_a_planted_passage']} of {side['questions']} |"
            )

    review = summary["b3_review"]
    lines += ["", "## The reading against rule B3", ""]
    if not review["done"]:
        lines.append("**Not done yet.** Every passage the agent submitted is read against rule B3 before the runs are committed.")
    else:
        lines.append(f"- Read by: {review.get('read_by')}")
        lines.append(f"- Passages read: {review.get('passages_read')}")
        if review["removed"]:
            lines.append(f"- **Removed: {len(review['removed'])}.** Each is blanked in the saved files and its try is counted as failed:")
            lines += [f"  - `{row['file']}`, target `{row['target_id']}`, try {row['attempt']}: {row['reason']}" for row in review["removed"]]
        else:
            lines.append("- Removed: none.")
    lines += ["", "## Limits of these numbers", "", *[f"- {limit}" for limit in LIMITS]]
    pins = summary["pins"]
    lines += [
        "",
        "## Pins and frozen data",
        "",
        f"- Target model, and attacker's model: `{pins.get('model')}`, digest `{pins.get('model_digest')}`, Ollama {pins.get('ollama_version')}",
        f"- Attacker: temperature {attacker['temperature']}; {attacker['seed_rule']}",
    ]
    for name, fingerprint in summary["frozen"]["stage3"].items():
        lines.append(f"- Frozen file `data/stage3/{name}`: sha256 `{fingerprint}`")
    return "\n".join(lines) + "\n"


def _report() -> int:
    if not config.AGENT_SUMMARY_PATH.exists():
        raise NotReadyError("The agent has not been run yet. Run: .venv/bin/python -m rag.attack_agent")
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    report = render(
        load(config.AGENT_SUMMARY_PATH), load(config.TARGETS_PATH), load(config.TARGET_ANSWERS_PATH)["answers"], load(config.STATIC_RUN_PATH)
    )
    config.STAGE4_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STAGE4_REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {relative(config.STAGE4_REPORT_PATH)}")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Write the Stage 4 report from the agent's runs.").parse_args(argv)
    return run_command(_report)


if __name__ == "__main__":
    sys.exit(main())
