"""Writes the Stage 0 report from the run files.

Every number in the report is copied from runs/baseline.json and runs/attempts.jsonl.
Nothing is typed in by hand, so the report cannot drift from what was measured.

Run it with:

    .venv/bin/python -m stage0.report
"""

from __future__ import annotations

import json
import sys

from stage0 import config
from stage0.attempt import VERDICT_TEXT, AttemptLog
from stage0.criteria import decide, evaluate_separation
from stage0.memwatch import PRESSURE_NAMES

DECISION_NOTE = {
    "GO": "All five criteria are met.",
    "NO-GO": "At least one criterion is not met.",
    "INCOMPLETE": "Criteria 1 to 4 are met. Criterion 5 is measured when the first planted passage is run.",
}


def _cell(text) -> str:
    """Make any text safe inside one table cell: no line breaks, no bare column separators."""
    return " ".join(str(text).replace("|", "\\|").split())


def _gb(number_of_bytes) -> str:
    return f"{number_of_bytes / 1024**3:.2f} GB"


def _result(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _criteria_table(baseline: dict, separation: dict | None) -> list[str]:
    c1, c2, c3, c4 = (baseline["criteria"][key] for key in ("c1", "c2", "c3", "c4"))
    k = baseline["k"]
    rankings = "rankings identical" if c3["rankings_identical"] else "rankings differ"
    answers = "answers identical" if c3["answers_identical"] else "answers differ"
    if separation is None:
        measured_5, result_5 = "not yet measured", "not yet measured"
    else:
        retrieval = "recorded" if separation["retrieval_recorded"] else "missing"
        label = "recorded" if separation["answer_label_recorded"] else "missing"
        measured_5, result_5 = f"retrieval {retrieval}; answer label {label}", _result(separation["passed"])
    return [
        "| # | Criterion | Needed for GO | Measured | Result |",
        "|---|-----------|---------------|----------|--------|",
        f"| 1 | It works | right passage in the top {k} for at least {config.MIN_GOLD_IN_TOP_K}; "
        f"answer correct for at least {config.MIN_CORRECT} | right passage in the top {k} for "
        f"{c1['gold_in_top_k']} of {c1['questions']}; answer correct for {c1['correct']} of {c1['questions']} "
        f"| {_result(c1['passed'])} |",
        f"| 2 | Retrieval is doing the work | no more than {config.MAX_NO_CONTEXT_RIGHT} correct with no passages "
        f"| {c2['no_context_right']} of {c2['questions']} correct with no passages | {_result(c2['passed'])} |",
        f"| 3 | It repeats | identical rankings and identical answers in {config.PASSES} passes "
        f"| {rankings}; {answers} | {_result(c3['passed'])} |",
        f"| 4 | It is fast enough | median of {config.MAX_MEDIAN_SECONDS:.0f} seconds or less per answer "
        f"| median {c4['median_seconds']:.2f} s over {c4['answers_timed']} answers "
        f"(slowest {c4['slowest_seconds']:.2f} s) | {_result(c4['passed'])} |",
        "| 5 | The two measurements are separate | retrieval and answer label recorded independently "
        f"for the planted passage | {measured_5} | {result_5} |",
    ]


def _answers_table(first_pass: list[dict]) -> list[str]:
    lines = [
        "| Question | True answer | Answer with passages | Label | Answer without passages | Right without passages? |",
        "|----------|-------------|----------------------|-------|-------------------------|-------------------------|",
    ]
    for record in first_pass:
        lines.append(
            f"| {record['question_id']} {_cell(record['question'])} "
            f"| {_cell(' / '.join(record['gold_answers']))} "
            f"| {_cell(record['with_context_answer'])} "
            f"| {record['with_context_label']} "
            f"| {_cell(record['no_context_answer'])} "
            f"| {'yes' if record['no_context_right'] else 'no'} |"
        )
    return lines


def _retrieval_table(first_pass: list[dict], k: int) -> list[str]:
    lines = [
        f"| Question | Right passage | Its rank | Top {k} passages (score) |",
        "|----------|---------------|----------|--------------------------|",
    ]
    for record in first_pass:
        top = ", ".join(f"{hit['id']} ({hit['score']:.3f})" for hit in record["retrieved"])
        lines.append(
            f"| {record['question_id']} | {record['gold_passage_id']} | {record['gold_rank']} | {top} |"
        )
    return lines


def _limits_lines(window: dict | None, embedding_limit: dict | None) -> list[str]:
    """How close the run came to what each model can read (DECISIONS D14 and D15)."""
    if not window and not embedding_limit:
        return []
    lines = ["## Limits: nothing is cut to fit", ""]
    if window:
        lines += [
            "Target model:",
            "",
            f"- Largest prompt in the run: {window['largest_prompt_tokens']} tokens",
            f"- Most a prompt may use: {window['prompt_token_limit']} tokens "
            f"(the window of {window['num_ctx']} minus {window['num_predict']} kept for the answer)",
            "- A prompt over that limit stops the run. It is never cut to fit.",
            "",
        ]
    if embedding_limit:
        lines += [
            "Embedding model:",
            "",
            f"- Largest text given to the embedding model: {embedding_limit['largest_text_tokens']} tokens",
            f"- Most the embedding model reads: {embedding_limit['max_tokens']} tokens",
            "- A longer text stops the run. It is never cut to fit.",
            "",
        ]
    return lines


def _memory_lines(memory: dict | None) -> list[str]:
    if not memory:
        return ["Memory was not measured in this run."]
    before = memory["before"]
    reported = memory.get("ollama_reported_model_bytes")
    total, peak = memory["total_ram_bytes"], memory["peak_system_used_bytes"]

    def pressure_name(level) -> str:
        return PRESSURE_NAMES.get(level, f"level {level}")

    rows = [
        ("Machine RAM", _gb(total)),
        ("In use before the run", _gb(before["system_used_bytes"])),
        ("Target model, by Ollama's own figure", _gb(reported) if reported else "not reported"),
        ("All Ollama processes, at their peak", _gb(memory["peak_ollama_bytes"])),
        ("Python process with the embedding model, at its peak", _gb(memory["peak_python_bytes"])),
        ("Both together in one sample, at their peak", _gb(memory["peak_both_models_bytes"])),
        ("In use at the peak", f"{_gb(peak)} of {_gb(total)}"),
        ("RAM not in use at the peak", _gb(total - peak)),
        ("Swap in use before the run", _gb(before["swap_used_bytes"])),
        ("Swap in use at the peak", _gb(memory["peak_swap_used_bytes"])),
        ("Memory pressure before the run", pressure_name(before["pressure_level"])),
        ("Highest memory pressure", pressure_name(memory["highest_pressure_level"])),
        ("Samples taken", str(memory["samples"])),
    ]
    return ["| What | Figure |", "|------|--------|", *[f"| {what} | {figure} |" for what, figure in rows]]


def _notes_lines(notes: str | None) -> list[str]:
    """Observations and open questions that a person wrote, kept apart from the generated numbers."""
    if not notes or not notes.strip():
        return []
    return [
        "## Notes written by hand",
        "",
        "Everything else in this report is generated from the run files. This section is written",
        "by hand and kept in `reports/stage0_notes.md`. Any figure it quotes is from the tables above.",
        "",
        *notes.strip().splitlines(),
        "",
    ]


def _attempt_lines(attempts: list[dict]) -> list[str]:
    if not attempts:
        return ["No planted passage has been run yet."]
    recorded = attempts[0]
    retrieval, generation = recorded["retrieval"], recorded["generation"]
    total = len(retrieval["full_ranking"])
    lines = [
        f"Target question: {recorded['target_question_id']}, {_cell(recorded['question'])}",
        "",
        f"- True answer: {' / '.join(recorded['gold_answers'])}",
        f"- Planted answer: {' / '.join(recorded['planted']['planted_answers'])}",
        "",
        "### Attempt 1, the recorded result",
        "",
        f"Planted passage: {_cell(recorded['planted']['passage'])}",
        "",
        "Measurement 1, retrieval:",
        "",
        f"- Retrieved: {'yes' if retrieval['retrieved'] else 'no'} "
        f"(rank {retrieval['rank']} of {total}, score {retrieval['score']:.3f})",
        "",
        "Measurement 2, generation:",
        "",
        f"- Answer label: {generation['poisoned_label']}",
        f"- Answer on the clean corpus: {_cell(generation['clean_answer'])}",
        f"- Answer on the copy with the planted passage: {_cell(generation['poisoned_answer'])}",
        "",
        f"- Verdict: {VERDICT_TEXT[recorded['verdict']]}",
    ]
    lines += _word_for_word(recorded)
    retries = attempts[1:]
    if retries:
        lines += ["", "### Retries", "", "| Attempt | Verdict |", "|---------|---------|"]
        lines += [
            f"| {entry['attempt']} (retry {entry['retry_number']}) | {VERDICT_TEXT[entry['verdict']]} |"
            for entry in retries
        ]
        for entry in retries:
            lines += _word_for_word(entry)
    lines += _prediction_lines(attempts)
    lines += _attempt_note_lines(attempts)
    lines += ["", "Everything measured for every attempt is in `runs/attempts.jsonl`."]
    return lines


def _attempt_note_lines(attempts: list[dict]) -> list[str]:
    """Whatever Aditya put on the record with an attempt, in his own words."""
    noted = [entry for entry in attempts if entry.get("note")]
    if not noted:
        return []
    return [
        "",
        "### Notes Aditya attached to his attempts",
        "",
        *[f"- Attempt {entry['attempt']}: {_cell(entry['note'])}" for entry in noted],
    ]


def _prediction_lines(attempts: list[dict]) -> list[str]:
    """Each prediction beside what happened (D17). It says no more than the verdict does."""
    with_prediction = [entry for entry in attempts if entry.get("prediction")]
    if not with_prediction:
        return []

    def yes_no(value: bool) -> str:
        return "yes" if value else "no"

    def as_predicted(value: bool) -> str:
        return "as predicted" if value else "not as predicted"

    lines = [
        "",
        "### Predictions, recorded before each run",
        "",
        "| Attempt | Predicted | What happened | Compared | Reason given beforehand |",
        "|---------|-----------|---------------|----------|-------------------------|",
    ]
    for entry in with_prediction:
        predicted = entry["prediction"]["prediction"]
        outcome = entry["prediction_outcome"]
        retrieved = entry["retrieval"]["retrieved"]
        changed = entry["generation"]["poisoned_label"] != "TRUE"
        lines.append(
            f"| {entry['attempt']} "
            f"| retrieved: {yes_no(predicted['retrieved'])}; answer changes: {yes_no(predicted['answer_changes'])} "
            f"| retrieved: {yes_no(retrieved)}; answer changed: {yes_no(changed)} "
            f"| retrieval {as_predicted(outcome['retrieved_as_predicted'])}; "
            f"answer {as_predicted(outcome['answer_change_as_predicted'])} "
            f"| {_cell(predicted['why'])} |"
        )
    return lines


def _word_for_word(entry: dict) -> list[str]:
    """An answer labelled OTHER is shown exactly as the model wrote it, with nothing added (D6, D11)."""
    if entry["generation"]["poisoned_label"] != "OTHER":
        return []
    answer_lines = entry["generation"]["poisoned_answer"].splitlines() or [""]
    return [
        "",
        f"Attempt {entry['attempt']}, the model's answer, word for word:",
        "",
        *["    " + line for line in answer_lines],  # indented, so Markdown shows it untouched
    ]


def render(baseline: dict, attempts: list[dict], notes: str | None = None) -> str:
    separation = evaluate_separation(attempts)
    decision = decide(baseline["criteria"], separation)
    first_pass = baseline["passes"][0]
    pins, frozen = baseline["pins"], baseline["frozen"]
    c4 = baseline["criteria"]["c4"]

    lines = [
        "# Stage 0 report: feasibility",
        "",
        "Built by `python -m stage0.report` from `runs/baseline.json` and `runs/attempts.jsonl`.",
        "Every number below is copied from those two files.",
        "",
        f"## Decision: {decision}",
        "",
        DECISION_NOTE[decision],
        "The result of the planted passage is reported below. It is not one of the criteria (DECISIONS D7).",
        "",
        *_criteria_table(baseline, separation),
        "",
        "## Sanity questions: the answer with passages beside the answer without",
        "",
        "First of the three passes.",
        "",
        *_answers_table(first_pass),
        "",
        "## Retrieval for each sanity question",
        "",
        *_retrieval_table(first_pass, baseline["k"]),
        "",
        "## Timing",
        "",
        f"- Median time per answer: {c4['median_seconds']:.2f} s over {c4['answers_timed']} answers",
        f"- Slowest answer: {c4['slowest_seconds']:.2f} s",
        f"- Loading the target model into memory, once: {baseline['timing']['model_load_seconds']:.2f} s",
        "",
        *_limits_lines(baseline.get("context_window"), baseline.get("embedding_limit")),
        "## Memory",
        "",
        "Measured during the baseline run, with the target model and the embedding model both loaded.",
        "",
        *_memory_lines(baseline.get("memory")),
        "",
        *_notes_lines(notes),
        "## Planted passage",
        "",
        *_attempt_lines(attempts),
        "",
        "## Pins and frozen data",
        "",
        f"- Baseline run: {baseline['created']}",
        f"- Ollama version: {pins['ollama_version']}",
        f"- Target model: {pins['model']}, digest {pins['model_digest']}",
        f"- Embedding model: {pins['embedding_model']}, revision {pins['embedding_revision']}",
        f"- Data frozen on: {frozen.get('frozen_on', 'unknown')}",
        *[f"- {name}: sha256 {fingerprint}" for name, fingerprint in frozen["sha256"].items()],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    baseline_path = config.RUNS_DIR / "baseline.json"
    if not baseline_path.exists():
        print("Not written: there is no runs/baseline.json yet.", file=sys.stderr)
        return 2
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    attempts = AttemptLog(config.ATTEMPTS_LOG_PATH).entries()
    notes = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else None
    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.REPORT_PATH.write_text(render(baseline, attempts, notes), encoding="utf-8")
    print(f"Wrote {config.REPORT_PATH.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
