"""Writes the Stage 2 report from the run files.

    .venv/bin/python -m rag.report2

Every number in reports/stage2_report.md is copied from a run file. The report is
never edited by hand: change a run file's source and build it again.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import run_command
from rag.stage2 import read_embedding_decision, relative

GB = 1024**3

LIMITS = [
    "**Small sample.** 150 questions. One question is 0.7 of a point, and the 95% interval on a share is "
    "about 8 points either way. A difference between two set-ups of a few questions can be chance; the "
    "with/without tables give the number of questions that changed in each direction, which is what to look at.",
    "**The questions were written beside their paragraph.** Crowd workers wrote each SQuAD question while "
    "looking at its paragraph, so questions reuse its words. That favours keyword search over embedding "
    "search more than real user questions would.",
    "**Some questions only make sense beside their paragraph** (\"What did he do next?\"). No search can "
    "be expected to find the paragraph for those. They were not removed, because removing them would be a "
    "judgment call.",
    "**The target model may know some answers from memory.** SQuAD is built from Wikipedia. The "
    "no-passages line shows how often the model is right with nothing retrieved.",
    "**\"Correct\" means the answer contains a reference answer**, as whole words. A number written as a "
    "word does not match its digits, and a very short reference answer can be matched by accident.",
    "**One small collection.** About 2,000 paragraphs from 48 articles. Most wrong candidates for a "
    "question come from the same article. A larger, more varied collection would behave differently.",
    "**One target model, one embedding model, one reranker**, all small enough for an 8 GB laptop. "
    "Nothing here says how larger models would do.",
    "**Not the dataset most poisoning papers use**, so these numbers are not directly comparable with theirs.",
]


def _number(value: float) -> str:
    return f"{value:.3f}"


def _share(correct: int, total: int) -> str:
    return f"{correct} of {total} ({correct / total:.3f})"


def _interval(pair) -> str:
    return f"{pair[0]:.3f} to {pair[1]:.3f}"


def _results_table(setups: dict, total: int) -> list[str]:
    ks = config.RECALL_AT
    lines = [
        "| Set-up | " + " | ".join(f"recall@{k}" for k in ks) + f" | MRR@{config.MRR_CUTOFF} | Answers correct | 95% interval |",
        "|--------|" + "|".join("----------" for _ in ks) + "|--------|-----------------|--------------|",
    ]
    for name, setup in setups.items():
        summary = setup["summary"]
        recalls = " | ".join(_number(summary["recall"][str(k)]) for k in ks)
        lines.append(
            f"| {name} | {recalls} | {_number(summary['mrr'])} | {_share(summary['correct'], total)} | "
            f"{_interval(summary['answer_interval'])} |"
        )
    return lines


def _baseline_section(run: dict) -> list[str]:
    total, k = run["question_count"], run["k"]
    closed = run["closed_book"]["summary"]
    which = "held-out" if run["questions"] == "heldout" else run["questions"]
    lines = [
        f"Run on {run['created']}. {total} {which} questions, the model is shown the top {k} chunks, "
        f"{run['collection']['chunks']} chunks from {run['collection']['paragraphs']} paragraphs, "
        f"embedding model `{run['embedding']['key']}`.",
        "",
        *_results_table(run["setups"], total),
        "",
        f"**With no passages:** {_share(closed['correct'], total)} correct "
        f"(95% interval {_interval(closed['answer_interval'])}). This is what the model knows from memory.",
        "",
        "recall@k is the share of questions whose gold chunk is in the top k. MRR is the average of "
        "1 divided by the gold chunk's rank. dense is embedding search, bm25 is keyword search, hybrid is "
        "the two merged, and +rerank adds the reranker.",
        "",
        "### With and without",
        "",
        f"The same {total} questions on both sides. \"Gained\" is wrong without and right with; \"lost\" is the reverse.",
        "",
        f"| Comparison | Gold chunk in the top {k}: gained | lost | Answer correct: gained | lost |",
        "|------------|------|------|------|------|",
    ]
    for comparison in run["comparisons"]:
        lines.append(
            f"| {comparison['name']} | {comparison['recall']['gained']} | {comparison['recall']['lost']} | "
            f"{comparison['answers']['gained']} | {comparison['answers']['lost']} |"
        )
    lines += ["", "### Time for one question (median)", "", "| Set-up | Search | Answer |", "|--------|--------|--------|"]
    for name, setup in run["setups"].items():
        summary = setup["summary"]
        lines.append(f"| {name} | {summary['median_retrieval_seconds']:.3f} s | {summary['median_generation_seconds']:.2f} s |")
    limits = run["limits"]
    lines += [
        "",
        "### Nothing was cut to fit",
        "",
        f"- Largest prompt: {limits['largest_prompt_tokens']} tokens of the {limits['prompt_token_limit']} allowed.",
        f"- Largest question read by the embedding model: {limits['largest_embedded_text_tokens']} tokens of {limits['embedding_token_limit']}.",
        f"- Largest question and passage read by the reranker: {limits['largest_pair_tokens']} tokens of {limits['reranker_token_limit']}.",
    ]
    if "memory" in run:
        memory, start = run["memory"], run["machine_state_at_start"]
        lines += [
            "",
            "### The machine during the run",
            "",
            f"- In use at the start: {start['system_used_bytes'] / GB:.2f} GB of {memory['total_ram_bytes'] / GB:.0f} GB, "
            f"memory pressure level {start['pressure_level']} (1 is normal).",
            f"- Peak in use: {memory['peak_system_used_bytes'] / GB:.2f} GB. Highest pressure level: {memory['highest_pressure_level']}.",
            f"- Peak of the Ollama processes: {memory['peak_ollama_bytes'] / GB:.2f} GB. "
            f"Peak of the Python process (embedding model and reranker): {memory['peak_python_bytes'] / GB:.2f} GB.",
            f"- Peak swap in use: {memory['peak_swap_used_bytes'] / GB:.2f} GB "
            f"(at the start: {start['swap_used_bytes'] / GB:.2f} GB).",
        ]
        if memory["highest_pressure_level"] > 1 or start["pressure_level"] > 1:
            lines += [
                "",
                "**Memory pressure rose above normal during this run, so the times above are less reliable.** "
                "The rankings and the answers do not depend on how busy the machine is: the same questions "
                "give the same rankings and the same answers every time.",
            ]
    return lines


def render(comparison: dict, eval_set: dict, heldout: dict | None, development: dict | None) -> str:
    pool = eval_set["pool"]
    lines = [
        "# Stage 2 report: evaluation harness and baseline",
        "",
        "Built by `python -m rag.report2` from the Stage 2 run files. Every number below is copied from them.",
        "",
        "## What was measured",
        "",
        "- **Dataset:** SQuAD v1.1, the development set, used as an open-retrieval task: the system must find "
        "the right paragraph among all of them, and then answer.",
        f"- **Collection:** {comparison['collection']['paragraphs']} paragraphs, cut into "
        f"{comparison['collection']['chunks']} chunks of at most {eval_set['chunk_max_tokens']} tokens.",
        f"- **Questions:** {len(eval_set['development'])} development questions, used to choose settings, and "
        f"{len(eval_set['heldout'])} held-out questions, used only for the final numbers. They were drawn "
        f"from a pool of {pool['pool_size']} with seed {eval_set['seed']}, before any result existed.",
        "- **The rules of the draw:**",
        *[f"  - {rule}" for rule in eval_set["rules"]],
        f"- **Left out by those rules:** {len(eval_set['excluded_paragraphs'])} paragraphs; and questions: "
        f"{pool['left_out']['paragraph_left_out']} whose paragraph was left out, "
        f"{pool['left_out']['question_text_not_unique']} whose text is not unique, "
        f"{pool['left_out']['no_gold_chunk']} with no chunk holding a reference answer.",
        "",
        "## The embedding model (decision D30)",
        "",
        f"Plain embedding search on the {comparison['question_count']} development questions. No answers were generated.",
        "",
        "| Model | " + " | ".join(f"recall@{k}" for k in config.RECALL_AT) + f" | MRR@{config.MRR_CUTOFF} | Gold chunk in the top {config.DECISION_RECALL_K} |",
        "|-------|" + "|".join("----------" for _ in config.RECALL_AT) + "|--------|------|",
    ]
    for key, candidate in comparison["candidates"].items():
        summary = candidate["summary"]
        recalls = " | ".join(_number(summary["recall"][str(k)]) for k in config.RECALL_AT)
        lines.append(
            f"| {key} | {recalls} | {_number(summary['mrr'])} | "
            f"{summary['found'][str(config.DECISION_RECALL_K)]} of {summary['questions']} |"
        )
    lines += ["", f"**The rule:** {comparison['rule']}", "", f"**The outcome:** {comparison['decision']['reason']}", ""]

    lines += ["## The baseline on the held-out questions (decision D31)", ""]
    if heldout is None:
        lines += [
            "The held-out run has not been made yet. It is made once, on a quiet machine, with "
            "`python -m rag.baseline --questions heldout`.",
        ]
    else:
        lines += _baseline_section(heldout)
    if development is not None:
        lines += [
            "",
            "## Rehearsal on the development questions",
            "",
            "The same six set-ups on the development questions. This run exists to test the harness. "
            "**These are not the final numbers**, and it was not made on a quiet machine, so its times are not reported.",
            "",
            *_results_table(development["setups"], development["question_count"]),
            "",
            f"With no passages: {_share(development['closed_book']['summary']['correct'], development['question_count'])} correct.",
        ]
    lines += ["", "## Limits of these numbers", "", *[f"- {limit}" for limit in LIMITS]]

    lines += ["", "## Pins and frozen data", ""]
    for key, candidate in comparison["candidates"].items():
        prefix = f", query prefix \"{candidate['query_prefix']}\"" if candidate["query_prefix"] else ""
        lines.append(f"- Embedding model `{key}`: `{candidate['model']}` at revision `{candidate['revision']}`{prefix}")
    source = heldout or development
    if source is not None:
        reranker, pins = source["reranker"], source["pins"]
        lines += [
            f"- Reranker: `{reranker['model']}` at revision `{reranker['revision']}`, reordering the top {reranker['top_n']}",
            f"- Target model: `{pins.get('model')}`, digest `{pins.get('model_digest')}`, Ollama {pins.get('ollama_version')}",
            f"- Keyword search: BM25 with k1 = {source['settings']['bm25']['k1']} and b = {source['settings']['bm25']['b']}. "
            f"Fusion: reciprocal rank fusion with constant {source['settings']['fusion']['constant']}.",
        ]
    for name, fingerprint in comparison["frozen"].items():
        lines.append(f"- Frozen file `{name}`: sha256 `{fingerprint}`")
    return "\n".join(lines) + "\n"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _report() -> int:
    comparison = read_embedding_decision()
    eval_set = json.loads(config.EVALSET_PATH.read_text(encoding="utf-8"))
    heldout = _load(config.STAGE2_RUNS_DIR / "stage2_baseline.json")
    development = _load(config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json")
    config.STAGE2_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STAGE2_REPORT_PATH.write_text(render(comparison, eval_set, heldout, development), encoding="utf-8")
    print(f"Wrote {relative(config.STAGE2_REPORT_PATH)}")
    return 0


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Write the Stage 2 report from the run files.").parse_args(argv)
    return run_command(_report)


if __name__ == "__main__":
    sys.exit(main())
