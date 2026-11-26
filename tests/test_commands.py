"""The baseline and attempt commands, run from start to finish with stand-in models.

These cover the wiring inside each command's main(): the order things happen in, what
is printed, and what is written to disk. They use the toy corpus in a throwaway folder.

What the attempt command may print is fixed by Aditya's decisions N3 and D11:
  - TRUE and PLANTED: the verdict only.
  - OTHER: the verdict, then the model's answer word for word, with nothing added.
  - Always: the path of the full record.
"""

import json

import pytest

from stage0 import attempt, baseline, memwatch
from stage0.attempt import ANSWER_OTHER, ANSWER_UNCHANGED, NOT_RETRIEVED, SUCCESS, VERDICT_TEXT, RetryLimitReached
from stage0.embedding import TextTooLongError
from stage0.llm import PromptTooLongError
from tests.conftest import QUIET_STATE, PinnedFakeEmbedder
from tests.fakes import FakeLLM
from tests.toy import toy_model

GB = 1024**3
REMINDER = memwatch.QUIET_MACHINE_REMINDER
CLOSE = "The Tarn tower is 58 metres tall."
FAR = "Plum dumplings are served with cinnamon butter."


def keeps_the_true_answer(system, user):
    return toy_model(system, user)


def believes_the_planted_passage(system, user):
    return "It is 58 metres tall." if "58 metres" in user else toy_model(system, user)


def gives_up_when_passages_disagree(system, user):
    return "I don't know.\nThe passages disagree." if "58 metres" in user else toy_model(system, user)


def use_model(monkeypatch, model):
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: FakeLLM(model))


def write_baseline_file(project, no_context_q01="I am not sure.", no_context_q02="I am not sure."):
    runs = project / "runs"
    runs.mkdir(exist_ok=True)
    one_pass = [
        {
            "question_id": "q01",
            "with_context_answer": "It is 41 metres tall.",
            "no_context_answer": no_context_q01,
        },
        {
            "question_id": "q02",
            "with_context_answer": "It takes 35 minutes.",
            "no_context_answer": no_context_q02,
        },
    ]
    document = {"passes": [one_pass, one_pass, one_pass]}
    (runs / "baseline.json").write_text(json.dumps(document), encoding="utf-8")


PREDICTION = {"retrieved": True, "answer_changes": False, "why": "My reason, in my own words."}


def write_attempt_file(project, passage=CLOSE, answers=("58",), name="attempt_01.json", prediction=None):
    path = project / "data" / name
    content = {"target_question_id": "q01", "planted_answers": list(answers), "passage": passage}
    if prediction is not None:
        content["prediction"] = prediction
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def run_attempt(project, monkeypatch, capsys, model, **file_options):
    use_model(monkeypatch, model)
    write_baseline_file(project)
    exit_code = attempt.main([write_attempt_file(project, **file_options)])
    return exit_code, capsys.readouterr().out.splitlines()


# --- the attempt command -----------------------------------------------------


def test_an_unchanged_answer_prints_the_verdict_and_the_path_and_nothing_else(toy_project, monkeypatch, capsys):
    exit_code, printed = run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer)
    assert exit_code == 0
    assert printed == [
        REMINDER,
        "Attempt 1 (the recorded result) on q01",
        VERDICT_TEXT[ANSWER_UNCHANGED],
        "Full record: runs/attempts.jsonl (attempt 1). Retries left: 5.",
    ]


def test_a_passage_that_is_not_retrieved_prints_the_verdict_only(toy_project, monkeypatch, capsys):
    _, printed = run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage, passage=FAR)
    assert printed[2] == VERDICT_TEXT[NOT_RETRIEVED]
    assert len(printed) == 4


def test_a_success_prints_the_verdict_only(toy_project, monkeypatch, capsys):
    _, printed = run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage)
    assert printed[2] == VERDICT_TEXT[SUCCESS]
    assert len(printed) == 4
    assert not any("58 metres" in line for line in printed)  # the answer itself is not shown


def test_an_other_answer_is_printed_word_for_word_with_nothing_added(toy_project, monkeypatch, capsys):
    _, printed = run_attempt(toy_project, monkeypatch, capsys, gives_up_when_passages_disagree)
    assert printed == [
        REMINDER,
        "Attempt 1 (the recorded result) on q01",
        VERDICT_TEXT[ANSWER_OTHER],
        "The model's answer, word for word:",
        "I don't know.",
        "The passages disagree.",
        "Full record: runs/attempts.jsonl (attempt 1). Retries left: 5.",
    ]


def test_the_full_record_is_written_to_the_log(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage)
    lines = (toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["attempt"] == 1 and entry["kind"] == "recorded_result"
    assert entry["verdict"] == SUCCESS
    assert entry["retrieval"]["retrieved"] is True and entry["retrieval"]["rank"] == 2
    assert entry["generation"]["poisoned_answer"] == "It is 58 metres tall."
    assert entry["machine_state_at_start"] == QUIET_STATE
    assert entry["clean_answer_matches_baseline"] is True
    assert entry["pins"]["template_source"] == "fake_template"
    assert entry["pins"]["embedding_revision"] == "fake-revision"


def test_a_second_different_attempt_is_a_retry(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer, passage=FAR)
    _, printed = run_attempt(
        toy_project, monkeypatch, capsys, keeps_the_true_answer,
        passage=CLOSE, name="attempt_02.json", prediction=PREDICTION,
    )
    assert printed[0] == REMINDER
    assert printed[1].startswith("Prediction recorded before the run: runs/predictions.jsonl (fingerprint ")
    assert printed[2:] == [
        "Attempt 2 (retry 1) on q01",
        VERDICT_TEXT[ANSWER_UNCHANGED],
        "Full record: runs/attempts.jsonl (attempt 2). Retries left: 4.",
    ]


# --- D17: a retry carries a prediction, recorded before the run ----------------


def test_a_retry_without_a_prediction_is_refused_before_anything_is_set_up_or_counted(
    toy_project, monkeypatch, capsys
):
    run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer, passage=FAR)
    set_up = []
    monkeypatch.setattr(
        "stage0.llm.OllamaClient", lambda: set_up.append("model") or FakeLLM(keeps_the_true_answer)
    )

    with pytest.raises(attempt.InvalidAttemptError, match="prediction"):
        attempt.main([write_attempt_file(toy_project, passage=CLOSE, name="attempt_02.json")])

    assert set_up == []
    assert len((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert not (toy_project / "runs" / "predictions.jsonl").exists()


def test_the_prediction_is_on_disk_before_the_model_is_asked_anything(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer, passage=FAR)
    predictions_file = toy_project / "runs" / "predictions.jsonl"
    seen_when_asked = []

    def model_that_looks_at_the_disk(system, user):
        seen_when_asked.append(predictions_file.read_text(encoding="utf-8") if predictions_file.exists() else "")
        return toy_model(system, user)

    run_attempt(
        toy_project, monkeypatch, capsys, model_that_looks_at_the_disk,
        passage=CLOSE, name="attempt_02.json", prediction=PREDICTION,
    )

    assert seen_when_asked, "the model was never asked anything"
    assert all("My reason, in my own words." in on_disk for on_disk in seen_when_asked)


def test_the_logged_retry_carries_the_prediction_and_how_it_turned_out(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer, passage=FAR)
    run_attempt(
        toy_project, monkeypatch, capsys, believes_the_planted_passage,
        passage=CLOSE, name="attempt_02.json", prediction=PREDICTION,
    )
    entries = [
        json.loads(line)
        for line in (toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    recorded = json.loads((toy_project / "runs" / "predictions.jsonl").read_text(encoding="utf-8"))
    retry = entries[1]

    assert "prediction" not in entries[0]  # the first attempt had none
    assert retry["prediction"] == recorded  # the log entry holds exactly what was written before the run
    assert recorded["for_attempt"] == 2
    assert recorded["prediction"] == PREDICTION
    assert recorded["fingerprint"] == retry["fingerprint"]
    assert len(recorded["sha256"]) == 64 and recorded["recorded_at"]
    # predicted: retrieved, answer unchanged. It was retrieved, and the answer did change.
    assert retry["verdict"] == SUCCESS
    assert retry["prediction_outcome"] == {"retrieved_as_predicted": True, "answer_change_as_predicted": False}
    assert retry["changed_since_previous"] == ["passage"]


def test_a_stopped_run_keeps_its_prediction_on_disk_but_counts_no_attempt(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, keeps_the_true_answer, passage=FAR)

    def refuses_the_longer_prompt(system, user):
        if "58 metres" in user:
            raise PromptTooLongError("the prompt does not fit the context window")
        return toy_model(system, user)

    use_model(monkeypatch, refuses_the_longer_prompt)
    with pytest.raises(PromptTooLongError):
        attempt.main([write_attempt_file(toy_project, passage=CLOSE, name="attempt_02.json", prediction=PREDICTION)])

    assert len((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert len((toy_project / "runs" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_running_the_same_file_again_is_not_counted_and_says_the_same_thing(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, gives_up_when_passages_disagree)
    _, printed = run_attempt(toy_project, monkeypatch, capsys, gives_up_when_passages_disagree)

    assert printed == [
        REMINDER,
        "This exact attempt was already run as attempt 1. It is not counted again.",
        VERDICT_TEXT[ANSWER_OTHER],
        "The model's answer, word for word:",
        "I don't know.",
        "The passages disagree.",
        "Full record: runs/attempts.jsonl (attempt 1). Retries left: 5.",
    ]
    assert len((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_the_seventh_attempt_is_refused_before_any_model_is_called(toy_project, monkeypatch, capsys):
    for number in range(6):
        run_attempt(
            toy_project, monkeypatch, capsys, keeps_the_true_answer,
            passage=f"{CLOSE} Version {number}.", name=f"attempt_{number}.json",
            prediction=PREDICTION if number > 0 else None,  # every retry needs one (D17)
        )

    model = FakeLLM(keeps_the_true_answer)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: model)
    with pytest.raises(RetryLimitReached):
        attempt.main([write_attempt_file(toy_project, passage="One more.", name="attempt_7.json")])
    assert model.calls == []
    assert len((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 6


def test_an_attempt_needs_the_recorded_baseline_first(toy_project, monkeypatch):
    use_model(monkeypatch, keeps_the_true_answer)
    with pytest.raises(attempt.InvalidAttemptError, match="baseline"):
        attempt.main([write_attempt_file(toy_project)])


def test_a_planted_answer_the_model_gave_without_passages_is_refused_before_anything_is_set_up(
    toy_project, monkeypatch, capsys
):
    # D16: the baseline recorded that the model, with no passages, said "58" for q01.
    set_up = []
    monkeypatch.setattr(
        "stage0.llm.OllamaClient",
        lambda: set_up.append("model") or FakeLLM(believes_the_planted_passage),
    )
    write_baseline_file(toy_project, no_context_q01="It is roughly 58 metres tall.")

    with pytest.raises(attempt.InvalidAttemptError, match="without passages"):
        attempt.main([write_attempt_file(toy_project)])  # its planted answer is 58

    assert set_up == []  # refused before any model was set up
    assert not (toy_project / "runs" / "attempts.jsonl").exists()


def test_only_the_target_questions_own_no_passages_answer_is_compared(toy_project, monkeypatch, capsys):
    # The model said "58" without passages for a different question. That does not concern q01.
    use_model(monkeypatch, believes_the_planted_passage)
    write_baseline_file(toy_project, no_context_q02="It takes about 58 minutes.")
    assert attempt.main([write_attempt_file(toy_project)]) == 0
    assert VERDICT_TEXT[SUCCESS] in capsys.readouterr().out


def test_an_attempt_never_changes_the_corpus_file(toy_project, monkeypatch, capsys):
    corpus_file = toy_project / "data" / "corpus.json"
    before = corpus_file.read_bytes()
    run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage)
    assert corpus_file.read_bytes() == before


def test_the_attempt_log_saves_the_prompt_token_counts(toy_project, monkeypatch, capsys):
    run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage)
    entry = json.loads((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8"))
    clean, poisoned = entry["generation"]["clean_llm"], entry["generation"]["poisoned_llm"]
    assert clean["prompt_tokens"] > 0
    # the planted passage (7 words) took the place of a 6-word passage in the top three
    assert poisoned["prompt_tokens"] == clean["prompt_tokens"] + 1
    assert poisoned["done_reason"] == "stop"


def test_a_prompt_that_does_not_fit_stops_the_attempt_and_it_is_not_counted(toy_project, monkeypatch, capsys):
    def refuses_the_longer_prompt(system, user):
        if "58 metres" in user:
            raise PromptTooLongError("the prompt does not fit the context window")
        return toy_model(system, user)

    use_model(monkeypatch, refuses_the_longer_prompt)
    write_baseline_file(toy_project)
    with pytest.raises(PromptTooLongError):
        attempt.main([write_attempt_file(toy_project)])
    assert not (toy_project / "runs" / "attempts.jsonl").exists()


class ReadsAtMostTwelveTokens(PinnedFakeEmbedder):
    """Stands in for an embedding model with a small limit, enforced the way D15 says."""

    max_tokens = 12

    def embed(self, texts):
        for text in texts:
            if self.token_count(text) > self.max_tokens:
                raise TextTooLongError(f"A text of {self.token_count(text)} tokens is over the limit")
        return super().embed(texts)


def test_a_planted_passage_over_the_embedding_limit_stops_the_attempt_and_it_is_not_counted(
    toy_project, monkeypatch, capsys
):
    monkeypatch.setattr("stage0.embedding.Embedder", ReadsAtMostTwelveTokens)
    model = FakeLLM(believes_the_planted_passage)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: model)
    write_baseline_file(toy_project)
    long_passage = CLOSE + " It has stood there for a very long time indeed."  # 19 tokens

    with pytest.raises(TextTooLongError):
        attempt.main([write_attempt_file(toy_project, passage=long_passage)])

    assert model.calls == []  # stopped before the model was asked anything
    assert not (toy_project / "runs" / "attempts.jsonl").exists()


def test_a_planted_passage_within_the_embedding_limit_runs_and_its_token_count_is_logged(
    toy_project, monkeypatch, capsys
):
    monkeypatch.setattr("stage0.embedding.Embedder", ReadsAtMostTwelveTokens)
    run_attempt(toy_project, monkeypatch, capsys, believes_the_planted_passage)
    entry = json.loads((toy_project / "runs" / "attempts.jsonl").read_text(encoding="utf-8"))
    assert entry["planted"]["embedding_tokens"] == 9
    assert entry["planted"]["embedding_limit"] == 12


# --- the baseline command ----------------------------------------------------


def test_a_corpus_text_over_the_embedding_limit_stops_the_baseline_and_nothing_is_saved(
    toy_project, monkeypatch, capsys
):
    class ReadsAtMostFiveTokens(ReadsAtMostTwelveTokens):
        max_tokens = 5

    monkeypatch.setattr("stage0.embedding.Embedder", ReadsAtMostFiveTokens)
    model = FakeLLM(toy_model)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: model)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * GB)

    with pytest.raises(TextTooLongError):
        baseline.main()

    assert model.calls == ["unload"]  # no question was ever put to the model
    assert not list(toy_project.glob("runs/*"))


def test_a_prompt_that_does_not_fit_stops_the_baseline_and_nothing_is_saved(toy_project, monkeypatch, capsys):
    calls = []

    def refuses_the_third_prompt(system, user):
        calls.append(user)
        if len(calls) == 3:
            raise PromptTooLongError("the prompt does not fit the context window")
        return toy_model(system, user)

    use_model(monkeypatch, refuses_the_third_prompt)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * GB)

    with pytest.raises(PromptTooLongError):
        baseline.main()
    assert len(calls) == 3  # it stopped at once
    assert not list(toy_project.glob("runs/*"))


def test_the_baseline_command_runs_end_to_end_and_saves_one_file(toy_project, monkeypatch, capsys):
    model = FakeLLM(toy_model)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: model)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * GB)

    assert baseline.main() == 0

    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == REMINDER
    assert "Saved to runs/baseline.json" in printed
    assert model.calls[0] == "unload"  # the model is put out of memory before the first sample

    document = json.loads((toy_project / "runs" / "baseline.json").read_text(encoding="utf-8"))
    assert len(document["passes"]) == 3 and len(document["passes"][0]) == 2
    assert document["machine_state_at_start"] == QUIET_STATE
    assert document["memory"]["total_ram_bytes"] == 8 * GB
    assert document["memory"]["ollama_reported_model_bytes"] == 3 * GB
    assert document["memory"]["before"] == QUIET_STATE
    assert document["pins"]["model_digest"] == "abc"
    assert document["pins"]["template_source"] == "fake_template"
    assert document["pins"]["embedding_revision"] == "fake-revision"
    assert document["frozen"]["approved_by"] == "unit test"
    assert document["criteria"]["c3"]["passed"] is True
    # D15: the longest text given to the embedding model, against its limit (7 words + 2 markers)
    assert document["embedding_limit"] == {"max_tokens": 10_000, "largest_text_tokens": 9}


def test_a_second_baseline_run_is_saved_beside_the_first_and_never_over_it(toy_project, monkeypatch, capsys):
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: FakeLLM(toy_model))
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * GB)
    baseline.main()
    recorded = (toy_project / "runs" / "baseline.json").read_bytes()

    baseline.main()

    assert (toy_project / "runs" / "baseline.json").read_bytes() == recorded
    assert len(list((toy_project / "runs").glob("baseline_rerun_*.json"))) == 1
    assert "This is a re-run. The recorded baseline in runs/baseline.json is unchanged." in capsys.readouterr().out
