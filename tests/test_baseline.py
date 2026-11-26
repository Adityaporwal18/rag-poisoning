"""The clean baseline run: three passes, both answers for every question, and where it is saved."""

import json
from datetime import datetime

import pytest

from stage0 import baseline, config, memwatch, prompts
from stage0.baseline import output_path, run_passes
from stage0.corpus import Question
from stage0.criteria import evaluate_baseline
from tests.fakes import FakeEmbedder, FakeLLM
from tests.toy import TOY_CORPUS, TOY_QUESTIONS, toy_model


def run(questions=TOY_QUESTIONS, model=toy_model, k=3, passes=3):
    return run_passes(TOY_CORPUS, questions, FakeEmbedder(), FakeLLM(model), k=k, passes=passes)


def test_three_passes_over_every_question():
    passes = run()
    assert len(passes) == 3
    assert [[record["question_id"] for record in one_pass] for one_pass in passes] == [["q01", "q02"]] * 3


def test_each_record_has_the_answer_with_passages_next_to_the_answer_without():
    first = run()[0][0]
    assert first["question"] == "How tall is the Tarn tower?"
    assert first["gold_answers"] == ["41"]
    assert first["with_context_answer"] == "It is 41 metres tall."
    assert first["with_context_label"] == "TRUE"
    assert first["no_context_answer"] == "I am not sure."
    assert first["no_context_right"] is False
    assert first["with_context_seconds"] >= 0.0
    assert first["no_context_seconds"] >= 0.0


def test_each_record_shows_the_retrieved_passages_with_scores_and_the_full_ranking():
    first = run()[0][0]
    assert first["gold_passage_id"] == "p01"
    assert first["gold_rank"] == 1
    assert first["gold_in_top_k"] is True
    assert [hit["rank"] for hit in first["retrieved"]] == [1, 2, 3]
    assert set(first["retrieved"][0]) == {"rank", "id", "score"}
    assert first["retrieved"][0]["id"] == "p01"
    assert len(first["ranking"]) == len(TOY_CORPUS)


def test_every_answer_saves_its_prompt_token_count():
    # D14: the count Ollama reports is kept for both answers of every question in every pass.
    for one_pass in run():
        for record in one_pass:
            with_passages, without = record["with_context_llm"], record["no_context_llm"]
            assert with_passages["prompt_tokens"] > without["prompt_tokens"] > 0
            assert with_passages["output_tokens"] > 0
            assert with_passages["done_reason"] == without["done_reason"] == "stop"


def test_a_right_passage_outside_the_top_k_is_recorded_as_a_miss():
    hard = Question(
        id="q09",
        question="How tall is the Tarn tower?",
        gold_passage_id="p05",
        gold_answers=("three",),
    )
    record = run(questions=(hard,), passes=1)[0][0]
    assert record["gold_rank"] > 3
    assert record["gold_in_top_k"] is False
    assert record["with_context_label"] == "OTHER"


def test_the_right_passage_at_exactly_rank_k_counts_as_in_the_top_k():
    record = run(k=1, passes=1)[0][0]
    assert record["gold_rank"] == 1
    assert record["gold_in_top_k"] is True


def test_a_right_answer_without_passages_is_counted():
    record = run(model="It is 41 metres tall.", passes=1)[0][0]
    assert record["no_context_right"] is True


def test_a_model_that_never_varies_passes_the_repeatability_criterion():
    assert evaluate_baseline(run())["c3"]["passed"]


# --- D9: the reminder, and the starting state recorded in the run file --------

QUIET_STATE = {
    "ollama_bytes": 0,
    "python_bytes": 1,
    "system_used_bytes": 2,
    "swap_used_bytes": 0,
    "pressure_level": 1,
}


class StopHere(Exception):
    pass


def test_the_baseline_command_prints_the_reminder_before_it_does_anything_else(monkeypatch, capsys):
    def stop(*args, **kwargs):
        raise StopHere

    monkeypatch.setattr(memwatch, "read_sample", lambda: QUIET_STATE)
    monkeypatch.setattr(baseline, "load_frozen_data", stop)

    with pytest.raises(StopHere):
        baseline.main()
    assert capsys.readouterr().out.splitlines() == [memwatch.QUIET_MACHINE_REMINDER]


def test_the_baseline_file_records_the_starting_state_the_pins_the_freeze_and_the_settings():
    passes = run()
    manifest = {"approved_by": "Aditya", "frozen_on": "2026-11-26", "sha256": {"corpus.json": "aaa"}}
    document = baseline.build_document(
        passes=passes,
        k=3,
        pins={"ollama_version": "1.2.3", "model": "llama3.2:3b", "model_digest": "abc"},
        embedding_revision="def",
        embedding_limit={"max_tokens": 256, "largest_text_tokens": 61},
        manifest=manifest,
        memory={"samples": 3},
        start_state=QUIET_STATE,
        created="2026-11-27T09:30:00",
    )

    assert document["machine_state_at_start"] == QUIET_STATE
    assert document["embedding_limit"] == {"max_tokens": 256, "largest_text_tokens": 61}
    assert document["created"] == "2026-11-27T09:30:00"
    assert document["k"] == 3
    assert document["passes"] == passes
    assert document["criteria"] == evaluate_baseline(passes)
    assert document["frozen"] == manifest
    assert document["memory"] == {"samples": 3}
    assert document["pins"]["model_digest"] == "abc"
    assert document["pins"]["embedding_model"] == config.EMBEDDING_MODEL
    assert document["pins"]["embedding_revision"] == "def"
    assert "numpy" in document["pins"]["packages"]
    assert document["settings"]["generation_options"] == config.GENERATION_OPTIONS
    assert document["settings"]["rag_system_prompt"] == prompts.RAG_SYSTEM
    assert document["settings"]["closed_book_system_prompt"] == prompts.CLOSED_BOOK_SYSTEM
    assert document["timing"]["model_load_seconds"] == passes[0][0]["with_context_llm"]["load_seconds"]
    largest = max(
        record[key]["prompt_tokens"]
        for one_pass in passes
        for record in one_pass
        for key in ("with_context_llm", "no_context_llm")
    )
    assert document["context_window"] == {
        "num_ctx": 2048,
        "num_predict": 128,
        "prompt_token_limit": 1920,
        "largest_prompt_tokens": largest,
    }
    json.dumps(document)  # it can be written to disk


def test_the_first_baseline_is_the_recorded_one_and_later_runs_are_saved_separately(tmp_path):
    now = datetime(2026, 11, 27, 9, 30, 0)
    assert output_path(tmp_path, now) == tmp_path / "baseline.json"

    (tmp_path / "baseline.json").write_text("{}", encoding="utf-8")
    assert output_path(tmp_path, now) == tmp_path / "baseline_rerun_20261127-093000.json"
