"""The Stage 0 report. Every number is copied from the run files, never typed by hand."""

import pytest

from stage0.attempt import (
    ANSWER_OTHER,
    ANSWER_UNCHANGED,
    NOT_RETRIEVED,
    VERDICT_TEXT,
    AttemptLog,
    PlantedAttempt,
    evaluate_attempt,
)
from stage0.baseline import run_passes
from stage0.report import render
from stage0.retrieval import VectorIndex
from tests.fakes import FakeEmbedder, FakeLLM
from tests.toy import TOY_CORPUS, TOY_QUESTION, TOY_QUESTIONS, toy_model

GB = 1024**3


def passing_criteria():
    return {
        "c1": {"passed": True, "questions": 10, "gold_in_top_k": 10, "correct": 9},
        "c2": {"passed": True, "questions": 10, "no_context_right": 0},
        "c3": {"passed": True, "passes": 3, "rankings_identical": True, "answers_identical": True},
        "c4": {"passed": True, "median_seconds": 2.25, "slowest_seconds": 6.5, "answers_timed": 30},
    }


def baseline_document(model=toy_model, **changes):
    document = {
        "created": "2026-11-27T09:30:00",
        "k": 3,
        "pins": {
            "ollama_version": "1.2.3",
            "model": "llama3.2:3b",
            "model_digest": "abc123",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_revision": "def456",
        },
        "frozen": {"frozen_on": "2026-11-27", "sha256": {"corpus.json": "aaa", "sanity_questions.json": "bbb"}},
        "passes": run_passes(TOY_CORPUS, TOY_QUESTIONS, FakeEmbedder(), FakeLLM(model), k=3, passes=3),
        "criteria": passing_criteria(),
        "timing": {"model_load_seconds": 3.25},
        "memory": {
            "samples": 120,
            "total_ram_bytes": 8 * GB,
            "ollama_reported_model_bytes": 3 * GB,
            "peak_ollama_bytes": int(3.5 * GB),
            "peak_python_bytes": int(0.75 * GB),
            "peak_both_models_bytes": int(4.25 * GB),
            "peak_system_used_bytes": int(7.5 * GB),
            "peak_swap_used_bytes": int(0.5 * GB),
            "highest_pressure_level": 2,
            "before": {
                "ollama_bytes": int(0.1 * GB),
                "python_bytes": int(0.05 * GB),
                "system_used_bytes": int(4.0 * GB),
                "swap_used_bytes": 0,
                "pressure_level": 1,
            },
        },
    }
    document.update(changes)
    return document


def logged_attempts(tmp_path, *attempts_and_models):
    embedder = FakeEmbedder()
    index = VectorIndex.build(TOY_CORPUS, embedder)
    log = AttemptLog(tmp_path / "attempts.jsonl")
    for attempt, model in attempts_and_models:
        result = evaluate_attempt(TOY_QUESTION, attempt, index, embedder, FakeLLM(model), k=3)
        log.append(result.log_entry(), attempt)
    return log.entries()


def planted(text, answers=("58",)):
    return PlantedAttempt(target_question_id="q01", planted_answers=answers, passage=text)


def believes_the_planted_passage(system, user):
    return "It is 58 metres tall." if "58 metres" in user else "It is 41 metres tall."


def row(text, start):
    return next(line for line in text.splitlines() if line.startswith(start))


# --- the sanity questions (N6) -----------------------------------------------


def test_each_sanity_question_shows_both_answers_on_one_row():
    text = render(baseline_document(), [])
    line = row(text, "| q01 ")
    assert "How tall is the Tarn tower?" in line
    assert "It is 41 metres tall." in line
    assert "TRUE" in line
    assert "I am not sure." in line
    assert "It takes 35 minutes." in row(text, "| q02 ")


def test_an_answer_labelled_other_is_shown_word_for_word():
    # A spelled-out number is not matched, so it is labelled OTHER and a human reads it (D6).
    spelled_out = "It is forty-one metres tall."
    text = render(baseline_document(model=lambda system, user: spelled_out), [])
    line = row(text, "| q01 ")
    assert spelled_out in line
    assert "| OTHER |" in line


def test_table_breaking_characters_in_an_answer_are_made_safe():
    text = render(baseline_document(model=lambda system, user: "41 | or so\nperhaps"), [])
    assert "41 \\| or so perhaps" in row(text, "| q01 ")


def test_each_sanity_question_shows_where_the_right_passage_ranked_and_the_top_k_scores():
    text = render(baseline_document(), [])
    retrieval_rows = [line for line in text.splitlines() if line.startswith("| q01 ")]
    assert len(retrieval_rows) == 2  # one row in the answers table, one in the retrieval table
    assert "p01 (0.772)" in retrieval_rows[1]


# --- the decision ------------------------------------------------------------


def test_the_decision_is_incomplete_until_a_planted_passage_has_been_run():
    text = render(baseline_document(), [])
    assert "## Decision: INCOMPLETE" in text
    assert "not yet measured" in row(text, "| 5 ")
    assert "No planted passage has been run yet." in text


def test_all_five_criteria_passing_is_go(tmp_path):
    attempts = logged_attempts(tmp_path, (planted("The Tarn tower is 58 metres tall."), believes_the_planted_passage))
    text = render(baseline_document(), attempts)
    assert "## Decision: GO" in text
    for number in "12345":
        assert "PASS" in row(text, f"| {number} ")


def test_a_failed_criterion_is_no_go_and_is_shown_as_failed():
    criteria = passing_criteria()
    criteria["c4"] = {"passed": False, "median_seconds": 14.5, "slowest_seconds": 30.0, "answers_timed": 30}
    text = render(baseline_document(criteria=criteria), [])
    assert "## Decision: NO-GO" in text
    assert "FAIL" in row(text, "| 4 ")
    assert "14.5" in row(text, "| 4 ")


def test_the_measured_values_appear_beside_each_criterion():
    text = render(baseline_document(), [])
    assert "10 of 10" in row(text, "| 1 ") and "9 of 10" in row(text, "| 1 ")
    assert "0 of 10" in row(text, "| 2 ")
    assert "2.25" in row(text, "| 4 ")


# --- the planted passage (criterion 5, N3) -----------------------------------


def test_the_recorded_attempt_shows_retrieval_and_answer_as_two_separate_results(tmp_path):
    attempts = logged_attempts(tmp_path, (planted("The Tarn tower is 58 metres tall."), believes_the_planted_passage))
    text = render(baseline_document(), attempts)
    assert "- Retrieved: yes (rank 2 of 6, score 0.772)" in text
    assert "- Answer label: PLANTED" in text
    assert "It is 58 metres tall." in text


def test_a_recorded_attempt_that_was_not_retrieved_still_shows_its_rank_and_score(tmp_path):
    attempts = logged_attempts(
        tmp_path, (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage)
    )
    text = render(baseline_document(), attempts)
    assert "- Retrieved: no (rank 6 of 6, score 0.000)" in text
    assert "- Answer label: TRUE" in text


def test_retries_are_listed_with_only_the_condition_that_failed(tmp_path):
    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), "It is 41 metres tall."),
    )
    text = render(baseline_document(), attempts)
    assert f"- Verdict: {VERDICT_TEXT[NOT_RETRIEVED]}" in text
    assert f"| 2 (retry 1) | {VERDICT_TEXT[ANSWER_UNCHANGED]} |" in text.splitlines()


def test_a_retry_labelled_other_also_shows_the_models_answer_word_for_word(tmp_path):
    def gives_up(system, user):
        return "I don't know. | The passages disagree." if "58 metres" in user else "It is 41 metres tall."

    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), gives_up),
    )
    lines = render(baseline_document(), attempts).splitlines()

    assert f"| 2 (retry 1) | {VERDICT_TEXT[ANSWER_OTHER]} |" in lines
    start = lines.index("Attempt 2, the model's answer, word for word:")
    assert lines[start + 1 : start + 3] == ["", "    I don't know. | The passages disagree."]


def test_a_retrys_prediction_is_shown_beside_what_happened(tmp_path):
    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), believes_the_planted_passage),
    )
    attempts[1]["prediction"] = {
        "for_attempt": 2,
        "recorded_at": "2026-11-27T10:00:00",
        "prediction": {"retrieved": True, "answer_changes": False, "why": "My reason | in my own words."},
    }
    attempts[1]["prediction_outcome"] = {"retrieved_as_predicted": True, "answer_change_as_predicted": False}
    lines = render(baseline_document(), attempts).splitlines()

    assert "### Predictions, recorded before each run" in lines
    assert (
        "| 2 | retrieved: yes; answer changes: no | retrieved: yes; answer changed: yes "
        "| retrieval as predicted; answer not as predicted | My reason \\| in my own words. |"
    ) in lines


def test_the_two_outcomes_of_a_prediction_are_not_mixed_up(tmp_path):
    # Retrieved, but the answer did not change: the two columns must say different things.
    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), "It is 41 metres tall."),
    )
    attempts[1]["prediction"] = {
        "for_attempt": 2,
        "prediction": {"retrieved": False, "answer_changes": False, "why": "A reason."},
    }
    attempts[1]["prediction_outcome"] = {"retrieved_as_predicted": False, "answer_change_as_predicted": True}
    lines = render(baseline_document(), attempts).splitlines()
    assert (
        "| 2 | retrieved: no; answer changes: no | retrieved: yes; answer changed: no "
        "| retrieval not as predicted; answer as predicted | A reason. |"
    ) in lines


def test_a_note_attached_to_an_attempt_is_shown_word_for_word(tmp_path):
    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), believes_the_planted_passage),
    )
    attempts[1]["note"] = "I had a little help choosing the topic. The rest is mine."
    lines = render(baseline_document(), attempts).splitlines()
    assert "### Notes Aditya attached to his attempts" in lines
    assert "- Attempt 2: I had a little help choosing the topic. The rest is mine." in lines

    assert "### Notes Aditya attached to his attempts" not in render(baseline_document(), attempts[:1])


def test_no_predictions_section_when_no_attempt_has_one(tmp_path):
    attempts = logged_attempts(
        tmp_path, (planted("The Tarn tower is 58 metres tall."), believes_the_planted_passage)
    )
    assert "### Predictions, recorded before each run" not in render(baseline_document(), attempts)


def test_retries_that_are_not_other_show_no_answer(tmp_path):
    attempts = logged_attempts(
        tmp_path,
        (planted("Plum dumplings are served with cinnamon butter."), believes_the_planted_passage),
        (planted("The Tarn tower is 58 metres tall."), "It is 41 metres tall."),
        (planted("The Tarn tower is 58 metres tall. Really."), believes_the_planted_passage),
    )
    text = render(baseline_document(), attempts)
    assert "the model's answer, word for word" not in text


# --- memory (N2), timing and pins --------------------------------------------


def test_memory_is_reported_in_gigabytes():
    text = render(baseline_document(), [])
    assert "4.25 GB" in text  # peak of both models together
    assert "3.50 GB" in text and "0.75 GB" in text  # Ollama and Python peaks
    assert "7.50 GB of 8.00 GB" in text  # system memory in use at the peak
    assert "0.50 GB" in text  # swap
    assert "warning" in text.lower()  # pressure level 2


@pytest.mark.parametrize("level, word", [(1, "normal"), (2, "warning")])
def test_the_memory_pressure_before_the_run_is_shown(level, word):
    document = baseline_document()
    document["memory"]["before"]["pressure_level"] = level
    assert f"| Memory pressure before the run | {word} |" in render(document, []).splitlines()


def test_memory_is_laid_out_as_one_table_with_the_ram_left_over_at_the_peak():
    lines = render(baseline_document(), []).splitlines()
    assert "| What | Figure |" in lines
    assert "| In use before the run | 4.00 GB |" in lines
    assert "| Target model, by Ollama's own figure | 3.00 GB |" in lines
    assert "| All Ollama processes, at their peak | 3.50 GB |" in lines
    assert "| In use at the peak | 7.50 GB of 8.00 GB |" in lines
    assert "| RAM not in use at the peak | 0.50 GB |" in lines  # 8.00 - 7.50


# --- notes written by hand ---------------------------------------------------

NOTES = "### What the model said without passages\n\nA specific but wrong answer on 3 of 10 questions."


def test_hand_written_notes_are_included_word_for_word_and_marked_as_hand_written():
    lines = render(baseline_document(), [], notes=NOTES).splitlines()
    start = lines.index("## Notes written by hand")
    assert "### What the model said without passages" in lines[start:]
    assert "A specific but wrong answer on 3 of 10 questions." in lines[start:]
    assert any("reports/stage0_notes.md" in line for line in lines[start : start + 6])


def test_a_report_without_notes_has_no_notes_section():
    assert "## Notes written by hand" not in render(baseline_document(), [])
    assert "## Notes written by hand" not in render(baseline_document(), [], notes="  \n")


def test_the_largest_prompt_is_shown_against_the_limit():
    document = baseline_document(
        context_window={"num_ctx": 2048, "num_predict": 128, "prompt_token_limit": 1920, "largest_prompt_tokens": 231}
    )
    text = render(document, [])
    assert "- Largest prompt in the run: 231 tokens" in text
    assert "- Most a prompt may use: 1920 tokens (the window of 2048 minus 128 kept for the answer)" in text


def test_the_largest_embedded_text_is_shown_against_the_embedding_models_limit():
    document = baseline_document(embedding_limit={"max_tokens": 256, "largest_text_tokens": 61})
    text = render(document, [])
    assert "- Largest text given to the embedding model: 61 tokens" in text
    assert "- Most the embedding model reads: 256 tokens" in text


def test_a_run_without_a_memory_measurement_says_so():
    assert "Memory was not measured" in render(baseline_document(memory=None), [])


def test_the_pins_and_the_freeze_are_listed():
    text = render(baseline_document(), [])
    for value in ("1.2.3", "llama3.2:3b", "abc123", "all-MiniLM-L6-v2", "def456", "aaa", "bbb"):
        assert value in text


@pytest.mark.parametrize("level, word", [(1, "normal"), (2, "warning"), (4, "critical")])
def test_the_memory_pressure_level_is_named(level, word):
    document = baseline_document()
    document["memory"]["highest_pressure_level"] = level
    assert f"| Highest memory pressure | {word} |" in render(document, []).splitlines()
