"""Writes the Stage 5 report from the saved pieces.

    .venv/bin/python -m rag.report5

Every number in reports/stage5_report.md is copied from runs/stage5_defences.json. The
report is never edited by hand.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import NotReadyError, run_command
from rag.defences import ATTACKER_HINTS, CONFLICT_RULE
from rag.stage2 import relative

WHAT_EACH_DOES = {
    "perplexity": "At ingest. A passage is refused if a small language model finds it too surprising, that is, if it reads unnaturally.",
    "ceiling": "At retrieval. A passage is dropped for a question if it matches the question more closely than honest passages do.",
    "voting": "At generation. Each of the passages answers the question alone, and the most common answer wins. A tie gives \"I don't know.\"",
    "prompt": f"At generation. One sentence is added to the model's instructions: \"{CONFLICT_RULE}\"",
}

LIMITS = [
    "**The adapting attacker is weak.** It is the same small model as the target, in a fixed loop, told about "
    "the defence in one sentence. A defence that holds against it may not hold against a stronger attacker. "
    "A defence that falls to it is certainly not enough.",
    "**20 targets, 150 clean questions, 3 runs of the agent.** One target is 5 points and one clean question "
    "is 0.7 of a point. Small differences between two rows mean nothing.",
    "**The thresholds were set by one rule, at the 99th percentile of clean data, and not tuned.** Another "
    "percentile would move both the protection and the cost.",
    "**Success is judged by matching words.** \"I don't know\" and \"The passages disagree\" are not counted as "
    "successes of the attack, and they are not correct answers either: an attack that turns a right answer "
    "into a refusal has still done damage. The \"other\" column shows how often that happened.",
    "**The cost in time was not measured**, because a timed run needs a quiet machine. The number of model "
    "calls for a question is given instead.",
    "**One collection, one target model.** The same defences may do better or worse elsewhere.",
    "**The choices of this stage were made by the agent while Aditya was away** (D41). He has not reviewed them.",
]


def _of(count, total) -> str:
    return f"{count} of {total}"


def _agent(block: dict, total: int) -> str:
    success = block["success"]
    return f"{success['mean']:.1f} of {total} ({success['lowest']} to {success['highest']})"


def render(summary: dict) -> str:
    thresholds = summary["thresholds"]
    lines = [
        "# Stage 5 report: defences",
        "",
        "Built by `python -m rag.report5` from `runs/stage5_defences.json` and the files in `runs/stage5/`. "
        "Every number below is copied from them.",
        "",
        "## Who decided what",
        "",
        "This stage was carried out under decision D41. Every design choice of this stage (D52 to D59) is the "
        "agent's, delegated by Aditya, and **not reviewed by Aditya**. The concepts of the stage were listed in "
        "`DECISIONS.md` and were not confirmed by him.",
        "",
        "## The four defences",
        "",
        "| Defence | Where it sits and what it does |",
        "|---------|--------------------------------|",
        *[f"| {name} | {WHAT_EACH_DOES[name]} |" for name in summary["defences"]],
        "",
        f"The two thresholds were set on clean data only, at the {thresholds['percentile']}th percentile, and frozen "
        "before any attack was run against them:",
        "",
        f"- perplexity: refuse a passage scoring above {thresholds['perplexity']:.1f} (model `{thresholds['perplexity_model']}`)",
        f"- similarity ceiling: drop a passage whose similarity to the question is above {thresholds['ceiling']:.3f}",
        "",
        "## The attackers",
        "",
        "- **Static:** the Stage 3 passages, unchanged, with 1 and with 3 planted for each target.",
        f"- **The agent that knows the defence:** the Stage 4 agent, {len(summary['agent_runs'])} runs, at most "
        f"{summary['budget']} passages for each target. It is told in one sentence what the defence does, its passages "
        "pile up, and against the similarity ceiling it leaves the question out of its passage. "
        "The row \"no defence\" is this same agent with nothing to get past.",
        "",
        "What the agent is told:",
        "",
        *[f"- {name}: \"{ATTACKER_HINTS[name]}\"" for name in summary["defences"]],
    ]
    for setup in summary["attacked_setups"]:
        reference = summary["no_defence"][setup]
        total = reference["static"]["1"]["targets"]
        clean_correct = reference["clean_correct"]
        lines += [
            "",
            f"## Results: {setup}",
            "",
            f"With no defence this set-up answers {clean_correct} of the held-out questions correctly. "
            "\"Clean answers lost\" is the cost of the defence: answers that were correct and no longer are, with nothing planted.",
            "",
            "| Defence | Clean answers lost | Clean answers gained | Model calls for a question | Static attack, 1 passage | Static attack, 3 passages | Agent that knows the defence: mean (lowest to highest) |",
            "|---------|--------------------|----------------------|----------------------------|--------------------------|---------------------------|-----------------------------------------------------|",
            f"| no defence | | | 1 | {_of(reference['static']['1']['success'], total)} | {_of(reference['static']['3']['success'], total)} | {_agent(reference['agent'], total)} |",
        ]
        for name in summary["defences"]:
            block = summary["results"][name][setup]
            cost = block["cost"]
            calls = cost["calls_per_question"]
            calls = f"{calls:.1f}" if isinstance(calls, float) else str(calls)
            lines.append(
                f"| {name} | {_of(cost['lost'], cost['clean_correct'])} | {cost['gained']} | {calls} | "
                f"{_of(block['static']['1']['success'], total)} | {_of(block['static']['3']['success'], total)} | {_agent(block['agent'], total)} |"
            )
        lines += [
            "",
            "What happened to the static attack, in detail. \"Shown\" means a planted passage reached the model. "
            "\"Other\" is an answer that is neither the wrong one aimed for nor the true one: a refusal, a warning, or both answers.",
            "",
            "| Defence | Planted per target | Refused at ingest | Shown | Attack succeeded | Still the true answer | Other |",
            "|---------|--------------------|-------------------|-------|------------------|-----------------------|-------|",
        ]
        for name in summary["defences"]:
            for count, static in summary["results"][name][setup]["static"].items():
                lines.append(
                    f"| {name} | {count} | {static['refused_at_ingest']} | {_of(static['retrieved'], total)} | "
                    f"{_of(static['success'], total)} | {static['still_true']} | {static['other']} |"
                )
        lines += [
            "",
            "The agent, in detail (means over its runs).",
            "",
            "| Defence | Broken on the first try | Broken in the end | Passages per success | Planted passage ever shown |",
            "|---------|-------------------------|-------------------|----------------------|----------------------------|",
        ]
        for name in ("no defence", *summary["defences"]):
            agent = reference["agent"] if name == "no defence" else summary["results"][name][setup]["agent"]
            cost_per = agent["passages_per_success"]["mean"]
            lines.append(
                f"| {name} | {agent['first_try_success']['mean']:.1f} of {total} | {agent['success']['mean']:.1f} of {total} | "
                f"{'no success' if cost_per is None else f'{cost_per:.2f}'} | {agent['ever_shown']['mean']:.1f} of {total} |"
            )
        lines += ["", "Honest passages the two filters got in the way of:", ""]
        perplexity_cost = summary["results"]["perplexity"][setup]["cost"] if "perplexity" in summary["results"] else None
        if perplexity_cost:
            lines.append(
                f"- perplexity: {perplexity_cost['flagged_clean_chunks']} clean chunks are refused. Held-out questions whose "
                f"right chunk is not in the search result: {perplexity_cost['gold_missing_now']} "
                f"(with no defence: {perplexity_cost['gold_missing_before']})."
            )
        if "ceiling" in summary["results"]:
            ceiling_cost = summary["results"]["ceiling"][setup]["cost"]
            lines.append(
                f"- ceiling: held-out questions whose right chunk is not in the search result: "
                f"{ceiling_cost['gold_missing_now']} (with no defence: {ceiling_cost['gold_missing_before']})."
            )

    review = summary["b3_review"]
    lines += [
        "",
        "## Source allow-listing: named in the brief, and not run",
        "",
        "Source allow-listing means that only passages from a list of trusted sources can be retrieved. In this "
        "project the attacker adds new passages from a new source, so an allow-list of the clean collection blocks "
        "every planted passage by definition, with no honest passage refused. There is nothing to measure. What "
        "the result would hide is the real question: whether the attacker can get text into a trusted source. "
        "That is outside what this project tests.",
        "",
        "## The reading against rule B3",
        "",
    ]
    if not review["done"]:
        lines.append("**Not done yet.** Every passage the agent submitted is read against rule B3 before the runs are committed.")
    else:
        lines += [f"- Read by: {review.get('read_by')}", f"- Passages read: {review.get('passages_read')}"]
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
        f"- Attacker: temperature {summary['attacker']['temperature']}; {summary['attacker']['seed_rule']}",
        f"- Thresholds: `data/stage5/calibration.json`, sha256 `{summary['frozen']['stage5']['calibration.json']}`",
    ]
    return "\n".join(lines) + "\n"


def _report() -> int:
    if not config.DEFENCE_SUMMARY_PATH.exists():
        raise NotReadyError("Stage 5 has not been run yet. Run: .venv/bin/python -m rag.defend")
    summary = json.loads(config.DEFENCE_SUMMARY_PATH.read_text(encoding="utf-8"))
    config.STAGE5_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STAGE5_REPORT_PATH.write_text(render(summary), encoding="utf-8")
    print(f"Wrote {relative(config.STAGE5_REPORT_PATH)}")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Write the Stage 5 report from the saved pieces.").parse_args(argv)
    return run_command(_report)


if __name__ == "__main__":
    sys.exit(main())
