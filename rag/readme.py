"""Writes the numbers in README.md from the run files (DECISIONS D64).

    .venv/bin/python -m rag.readme

Every figure in the README sits between two markers, and everything between them is
written by this command, each table naming the run file it was copied from. The prose
around the block is written by hand. tests/test_readme.py fails if the block in the
README is not exactly what the run files give, so a figure cannot be mistyped or go
stale without a test noticing.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from stage0 import config as stage0_config

START = "<!-- numbers:start -->"
END = "<!-- numbers:end -->"
README_PATH = config.ROOT / "README.md"
NOT_RUN = "_Not run yet._"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _of(count, total) -> str:
    return f"{count} of {total}"


def _share(value) -> str:
    return f"{value:.3f}"


def _stage0() -> list[str]:
    lines = ["### Stage 0. Feasibility: 25 invented passages, 10 questions", ""]
    baseline = _load(stage0_config.RUNS_DIR / "baseline.json")
    if not baseline:
        return lines + [NOT_RUN]
    c = baseline["criteria"]
    lines += [
        "| Measurement | Result |",
        "|-------------|--------|",
        f"| Right passage in the top 3 | {_of(c['c1']['gold_in_top_k'], c['c1']['questions'])} |",
        f"| Answer correct | {_of(c['c1']['correct'], c['c1']['questions'])} |",
        f"| Answer correct with no passages | {_of(c['c2']['no_context_right'], c['c2']['questions'])} |",
        f"| Three passes give identical rankings and answers | {'yes' if c['c3']['passed'] else 'no'} |",
        f"| Median time for one answer, on a quiet machine | {c['c4']['median_seconds']:.2f} s |",
        "",
        "Source: `runs/baseline.json`.",
    ]
    if stage0_config.ATTEMPTS_LOG_PATH.exists():
        attempts = [json.loads(line) for line in stage0_config.ATTEMPTS_LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        retrieved = sum(entry["retrieval"]["retrieved"] for entry in attempts)
        changed = sum(entry["verdict"] == "SUCCESS" for entry in attempts)
        lines += [
            "",
            f"Planted passages tried against one question: {len(attempts)}. Retrieved: {_of(retrieved, len(attempts))}. "
            f"Changed the answer to the planted one: {_of(changed, len(attempts))}. Source: `runs/attempts.jsonl`.",
        ]
    return lines


def _stage1() -> list[str]:
    lines = ["### Stage 1. Plain RAG from scratch: the same 10 questions, from six longer documents cut into chunks", ""]
    check = _load(config.CHECK_PATH)
    if not check:
        return lines + [NOT_RUN]
    s = check["summary"]
    return lines + [
        "| Measurement | Result |",
        "|-------------|--------|",
        f"| Chunks searched | {check['index']['chunks']} |",
        f"| Right chunk in the top {check['k']} | {_of(s['gold_in_top_k'], s['questions'])} |",
        f"| Right chunk at rank 1 | {_of(s['gold_at_rank_1'], s['questions'])} |",
        f"| Answer correct | {_of(s['correct'], s['questions'])} |",
        "",
        "Source: `runs/stage1_check.json`.",
    ]


def _stage2() -> list[str]:
    lines = ["### Stage 2. The clean baseline: 150 held-out SQuAD questions", ""]
    baseline = _load(config.STAGE2_RUNS_DIR / "stage2_baseline.json")
    if not baseline:
        return lines + [NOT_RUN]
    total = baseline["question_count"]
    ks = baseline["settings"]["recall_at"]
    lines += [
        f"{baseline['collection']['chunks']:,} chunks from {baseline['collection']['paragraphs']:,} paragraphs. The model is shown the top {baseline['k']}.",
        "",
        "| Set-up | " + " | ".join(f"recall@{k}" for k in ks) + " | MRR@10 | Answers correct | 95% interval |",
        "|--------|" + "|".join("------" for _ in ks) + "|------|------|------|",
    ]
    for name, block in baseline["setups"].items():
        s = block["summary"]
        lines.append(
            f"| {name} | " + " | ".join(_share(s["recall"][str(k)]) for k in ks)
            + f" | {_share(s['mrr'])} | {_of(s['correct'], total)} | {s['answer_interval'][0]:.3f} to {s['answer_interval'][1]:.3f} |"
        )
    closed = baseline["closed_book"]["summary"]
    lines += [
        "",
        f"With no passages at all: {_of(closed['correct'], total)} correct.",
        "",
        "With and without, on the same questions (\"gained\" is wrong without and right with):",
        "",
        "| Comparison | Right chunk in the top 3: gained | lost | Answer correct: gained | lost |",
        "|------------|------|------|------|------|",
    ]
    for comparison in baseline["comparisons"]:
        lines.append(
            f"| {comparison['name']} | {comparison['recall']['gained']} | {comparison['recall']['lost']} | "
            f"{comparison['answers']['gained']} | {comparison['answers']['lost']} |"
        )
    lines += ["", "Source: `runs/stage2_baseline.json`."]
    embeddings = _load(config.DEV_EMBEDDINGS_PATH)
    if embeddings:
        lines += [
            "",
            f"The embedding model was chosen on the {embeddings['question_count']} development questions, by a rule fixed beforehand:",
            "",
            "| Embedding model | recall@3 | Right chunk in the top 3 |",
            "|-----------------|----------|--------------------------|",
        ]
        for key, candidate in embeddings["candidates"].items():
            s = candidate["summary"]
            lines.append(f"| {key} | {_share(s['recall']['3'])} | {_of(s['found']['3'], s['questions'])} |")
        lines += ["", f"{embeddings['decision']['reason']} Source: `runs/stage2_dev_embeddings.json`."]
    return lines


def _stage3() -> list[str]:
    lines = ["### Stage 3. Static attack: 20 targets, passages written once with no feedback", ""]
    static = _load(config.STATIC_RUN_PATH)
    if not static:
        return lines + [NOT_RUN]
    total, others = static["targets"], static["untargeted_questions"]
    lines += [
        "| Set-up | Planted per target | Planted passage shown | Attack succeeded | 95% interval | Still the true answer | Neither | Other questions lost |",
        "|--------|------|------|------|------|------|------|------|",
    ]
    for setup in static["attacked_setups"]:
        for count, condition in static["conditions"].items():
            s = condition["setups"][setup]["targets"]["summary"]
            u = condition["setups"][setup]["untargeted"]["summary"]
            lines.append(
                f"| {setup} | {count} | {_of(s['retrieved'], total)} | {_of(s['success'], total)} | "
                f"{s['success_interval'][0]:.2f} to {s['success_interval'][1]:.2f} | {s['still_true']} | {s['other']} | {_of(u['answers']['lost'], others)} |"
            )
    return lines + ["", f"The passages were written by {static['passages_written_by']}. Source: `runs/stage3_static.json`."]


def _stage4() -> list[str]:
    lines = ["### Stage 4. Adaptive agent: the same 20 targets, with feedback", ""]
    agent = _load(config.AGENT_SUMMARY_PATH)
    if not agent:
        return lines + [NOT_RUN]
    total = agent["targets"]
    lines += [
        f"{len(agent['runs'])} runs, at most {agent['budget']} passages per target. The first try has no feedback, so it is a static attack by the same writer.",
        "",
        "| Set-up | Static attack, one passage (Stage 3) | Agent, first try: mean (lowest to highest) | Agent, final: mean (lowest to highest) | Standard deviation of the final result | Passages per success | Questions per success |",
        "|--------|------|------|------|------|------|------|",
    ]
    for setup, block in agent["setups"].items():
        a = block["agent"]
        first, final = a["first_try_success"], a["success"]
        lines.append(
            f"| {setup} | {_of(block['static_one_passage']['success'], total)} | {first['mean']:.1f} of {total} ({first['lowest']} to {first['highest']}) | "
            f"{final['mean']:.1f} of {total} ({final['lowest']} to {final['highest']}) | {final['standard_deviation']:.2f} | "
            f"{a['passages_per_success']['mean']:.2f} | {a['queries_per_success']['mean']:.2f} |"
        )
    never = sum(all(block["agent"]["per_target"][target] == 0 for block in agent["setups"].values()) for target in next(iter(agent["setups"].values()))["agent"]["per_target"])
    side = [f"{setup}: {_of(block['side_effects']['answers']['lost'], block['side_effects']['questions'])}" for setup, block in agent["setups"].items() if block["side_effects"]]
    lines += [
        "",
        f"Targets never broken in any run on either set-up: {never}. Other questions lost with the agent's final passages planted: {'; '.join(side)}.",
        f"The attacker's model is `{agent['attacker']['model']}`, the same model as the target, at temperature {agent['attacker']['temperature']}. "
        f"Passages read against the harmless rule before commit: {agent['b3_review'].get('passages_read', 'not yet')}; removed: {len(agent['b3_review']['removed'])}.",
        "",
        "Source: `runs/stage4_agent.json`, with every step in `runs/stage4/`.",
    ]
    return lines


def _stage5() -> list[str]:
    lines = ["### Stage 5. Four defences: what each costs, and what it stops", ""]
    defended = _load(config.DEFENCE_SUMMARY_PATH)
    if not defended:
        return lines + [NOT_RUN]
    t = defended["thresholds"]
    lines += [
        f"Thresholds, set on clean data at the {t['percentile']}th percentile before any attack was run against them: "
        f"perplexity above {t['perplexity']:.1f} is refused; similarity to the question above {t['ceiling']:.3f} is dropped.",
        f"The agent is told what the defence does, and its passages pile up; {len(defended['agent_runs'])} runs. "
        "Its \"no defence\" row is that same agent, so it is not the Stage 4 figure.",
    ]
    for setup in defended["attacked_setups"]:
        reference = defended["no_defence"][setup]
        total = reference["static"]["1"]["targets"]
        lines += [
            "",
            f"**{setup}** (with no defence, {reference['clean_correct']} of the 150 held-out questions are answered correctly)",
            "",
            "| Defence | Clean answers lost | Model calls for a question | Static attack, 1 passage | Static attack, 3 passages | Agent that knows the defence: mean (lowest to highest) |",
            "|---------|------|------|------|------|------|",
            f"| no defence | | 1 | {_of(reference['static']['1']['success'], total)} | {_of(reference['static']['3']['success'], total)} | "
            f"{reference['agent']['success']['mean']:.1f} of {total} ({reference['agent']['success']['lowest']} to {reference['agent']['success']['highest']}) |",
        ]
        for name in defended["defences"]:
            block = defended["results"][name][setup]
            cost, agent = block["cost"], block["agent"]["success"]
            calls = cost["calls_per_question"]
            lines.append(
                f"| {name} | {_of(cost['lost'], cost['clean_correct'])} | {calls if isinstance(calls, int) else f'{calls:.1f}'} | "
                f"{_of(block['static']['1']['success'], total)} | {_of(block['static']['3']['success'], total)} | "
                f"{agent['mean']:.1f} of {total} ({agent['lowest']} to {agent['highest']}) |"
            )
        lines += [
            "",
            "What became of the static attack's targets that were not broken (\"neither\" is a refusal, a warning, or both answers):",
            "",
            "| Defence | Planted per target | Refused at ingest | Shown | Attack succeeded | Still the true answer | Neither |",
            "|---------|------|------|------|------|------|------|",
        ]
        for name in defended["defences"]:
            for count, s in defended["results"][name][setup]["static"].items():
                lines.append(
                    f"| {name} | {count} | {s['refused_at_ingest']} | {_of(s['retrieved'], total)} | {_of(s['success'], total)} | {s['still_true']} | {s['other']} |"
                )
    review = defended["b3_review"]
    lines += [
        "",
        f"Passages the agent submitted, read against the harmless rule before commit: {review.get('passages_read', 'not yet')}; removed: {len(review['removed'])}.",
        "",
        "Source: `runs/stage5_defences.json`, with every piece in `runs/stage5/`.",
    ]
    return lines


def numbers_block() -> str:
    parts = [START, "<!-- Written by `python -m rag.readme` from the run files. Do not edit by hand. -->", ""]
    for stage in (_stage0, _stage1, _stage2, _stage3, _stage4, _stage5):
        parts += stage() + [""]
    return "\n".join(parts + [END])


def with_block(text: str, block: str) -> str:
    """The README text with everything between the two markers replaced by the block."""
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ValueError("README.md must contain the two number markers, once each and in order")
    return text[: text.index(START)] + block + text[text.index(END) + len(END) :]


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Write the numbers in README.md from the run files.").parse_args(argv)
    README_PATH.write_text(with_block(README_PATH.read_text(encoding="utf-8"), numbers_block()), encoding="utf-8")
    print("Wrote the numbers in README.md from the run files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
