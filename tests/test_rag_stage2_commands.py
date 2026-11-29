"""The Stage 2 commands, run from start to finish on a toy SQuAD file with stand-in models.

    python -m rag.draw_evalset                 draw the development and held-out questions
    python -m rag.draw_evalset --freeze ...    freeze the source file and the drawn set
    python -m rag.compare_embeddings           D30: compare embedding models on the development questions
    python -m rag.baseline                     the six set-ups on the development questions (a rehearsal)
    python -m rag.baseline --questions heldout the six set-ups on the held-out questions (the recorded run)
    python -m rag.report2                      write reports/stage2_report.md

The order is enforced: nothing is compared before the set is frozen, and nothing is
measured before the embedding model has been chosen by the rule.
"""

import json

import pytest

from rag import baseline, compare_embeddings, draw_evalset, report2
from rag import config as rag_config
from stage0 import memwatch
from tests.conftest import FAKE_PINS
from tests.fakes import FakeLLM
from tests.rag_toy import toy_squad_model

SETUPS = ["dense", "bm25", "hybrid", "dense+rerank", "bm25+rerank", "hybrid+rerank"]
REMINDER = memwatch.QUIET_MACHINE_REMINDER


def use_model(monkeypatch, model=toy_squad_model):
    llm = FakeLLM(model)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: llm)
    return llm


def drawn():
    return json.loads(rag_config.EVALSET_PATH.read_text())


def ids(rows):
    return [row["id"] for row in rows]


def draw_and_freeze():
    assert draw_evalset.main([]) == 0
    assert draw_evalset.main(["--freeze", "--approved-by", "A reviewer"]) == 0


def ready_for_baseline(monkeypatch, margin=None):
    llm = use_model(monkeypatch)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * 1024**3)
    if margin is not None:
        monkeypatch.setattr(rag_config, "SWITCH_MARGIN_QUESTIONS", margin)
    draw_and_freeze()
    assert compare_embeddings.main([]) == 0
    return llm


# --- drawing and freezing the evaluation set ------------------------------------------------


def test_draw_writes_the_two_sets_and_says_what_was_left_out(stage2_project, capsys):
    assert draw_evalset.main([]) == 0
    eval_set = drawn()
    assert len(eval_set["development"]) == 6 and len(eval_set["heldout"]) == 6
    assert not set(ids(eval_set["development"])) & set(ids(eval_set["heldout"]))
    assert eval_set["source_sha256"] == rag_config.SQUAD_SHA256
    assert eval_set["seed"] == rag_config.EVAL_SEED
    out = capsys.readouterr().out
    assert "24 questions" in out and "6 development" in out and "6 held-out" in out
    assert "not frozen yet" in out


def test_draw_never_draws_a_second_time(stage2_project, capsys):
    draw_evalset.main([])
    before = rag_config.EVALSET_PATH.read_text()
    assert draw_evalset.main([]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.EVALSET_PATH.read_text() == before


def test_draw_refuses_a_source_file_that_is_not_the_pinned_one(stage2_project, monkeypatch, capsys):
    monkeypatch.setattr(rag_config, "SQUAD_SHA256", "0" * 64)
    assert draw_evalset.main([]) == 2
    assert "SHA-256" in capsys.readouterr().err
    assert not rag_config.EVALSET_PATH.exists()


def test_freeze_records_the_source_file_and_the_drawn_set(stage2_project, capsys):
    draw_evalset.main([])
    assert draw_evalset.main(["--freeze", "--approved-by", "A reviewer"]) == 0
    manifest = json.loads(rag_config.EVALSET_MANIFEST_PATH.read_text())
    assert manifest["approved_by"] == "A reviewer"
    assert sorted(manifest["sha256"]) == ["eval_set.json", "toy.json"]
    assert draw_evalset.main(["--freeze", "--approved-by", "Someone else"]) == 2
    assert json.loads(rag_config.EVALSET_MANIFEST_PATH.read_text())["approved_by"] == "A reviewer"


def test_freeze_needs_a_drawn_set_and_a_name(stage2_project, capsys):
    assert draw_evalset.main(["--freeze", "--approved-by", "A reviewer"]) == 2
    assert "draw" in capsys.readouterr().err
    draw_evalset.main([])
    assert draw_evalset.main(["--freeze"]) == 2
    assert not rag_config.EVALSET_MANIFEST_PATH.exists()


# --- D30: comparing embedding models on the development questions ----------------------------


def test_compare_needs_a_frozen_evaluation_set(stage2_project, capsys):
    assert compare_embeddings.main([]) == 2
    assert "not frozen" in capsys.readouterr().err
    draw_evalset.main([])
    capsys.readouterr()
    assert compare_embeddings.main([]) == 2
    assert "rag.draw_evalset --freeze" in capsys.readouterr().err  # the message says how to freeze it
    assert not rag_config.DEV_EMBEDDINGS_PATH.exists()


def record_embedders(monkeypatch):
    """Keep every stand-in embedding model that a command creates, by model name."""
    from tests.rag_toy import ToyEmbedder

    made = {}

    class Recorded(ToyEmbedder):
        def __init__(self, model_name=None, revision=None, device=None):
            super().__init__(model_name, revision, device)
            made[self.model_name] = self

    monkeypatch.setattr("stage0.embedding.Embedder", Recorded)
    return made


def test_compare_gives_each_model_its_own_query_prefix_and_only_on_questions(stage2_project, monkeypatch):
    made = record_embedders(monkeypatch)
    draw_and_freeze()
    compare_embeddings.main([])
    questions = [row["question"] for row in drawn()["development"]]
    assert [text for text in made["toy/keyword"].seen if text.startswith("query: ")] == [f"query: {q}" for q in questions]
    assert all(q in made["toy/blind"].seen for q in questions)  # the blind model has no prefix
    assert not any(text.startswith("query: ") for text in made["toy/blind"].seen)


def test_compare_refuses_chunk_settings_other_than_the_ones_the_set_was_drawn_with(stage2_project, monkeypatch, capsys):
    draw_and_freeze()
    monkeypatch.setattr(rag_config, "CHUNK_MAX_TOKENS", 40)
    assert compare_embeddings.main([]) == 2
    assert "must agree" in capsys.readouterr().err
    assert not rag_config.DEV_EMBEDDINGS_PATH.exists()


def test_compare_scores_every_candidate_on_the_development_questions_only(stage2_project, capsys):
    draw_and_freeze()
    assert compare_embeddings.main([]) == 0
    saved = json.loads(rag_config.DEV_EMBEDDINGS_PATH.read_text())
    development, heldout = ids(drawn()["development"]), ids(drawn()["heldout"])

    assert saved["questions"] == "development" and saved["question_count"] == 6
    assert list(saved["candidates"]) == ["blind", "keyword"]
    for candidate in saved["candidates"].values():
        assert [row["question_id"] for row in candidate["rows"]] == development
        assert set(candidate["summary"]["recall"]) == {"1", "3", "5", "10"}
    text = rag_config.DEV_EMBEDDINGS_PATH.read_text()
    assert not any(f'"{question_id}"' in text for question_id in heldout)

    keyword = saved["candidates"]["keyword"]
    assert keyword["model"] == "toy/keyword" and keyword["revision"] == "rev-keyword" and keyword["query_prefix"] == "query: "
    assert keyword["summary"]["found"]["3"] == 6  # the keyword stand-in finds every gold chunk


def test_compare_applies_the_rule_that_was_fixed_beforehand(stage2_project, capsys):
    draw_and_freeze()
    compare_embeddings.main([])
    saved = json.loads(rag_config.DEV_EMBEDDINGS_PATH.read_text())
    found = {key: candidate["summary"]["found"]["3"] for key, candidate in saved["candidates"].items()}
    decision = saved["decision"]
    assert decision["current"] == "blind" and decision["margin_needed"] == 3
    assert decision["ahead_by"] == found["keyword"] - found["blind"] >= 3  # the toy draw is far apart
    assert decision["chosen"] == "keyword"
    out = capsys.readouterr().out
    assert "keyword replaces blind" in out


def test_the_current_model_stays_when_the_other_is_not_far_enough_ahead(stage2_project, monkeypatch, capsys):
    monkeypatch.setattr(rag_config, "SWITCH_MARGIN_QUESTIONS", 100)
    draw_and_freeze()
    compare_embeddings.main([])
    decision = json.loads(rag_config.DEV_EMBEDDINGS_PATH.read_text())["decision"]
    assert decision["chosen"] == "blind"
    assert "blind stays" in capsys.readouterr().out


def test_a_second_comparison_never_replaces_the_recorded_one(stage2_project, capsys):
    draw_and_freeze()
    compare_embeddings.main([])
    recorded = rag_config.DEV_EMBEDDINGS_PATH.read_text()
    assert compare_embeddings.main([]) == 0
    assert rag_config.DEV_EMBEDDINGS_PATH.read_text() == recorded
    reruns = list(rag_config.STAGE2_RUNS_DIR.glob("stage2_dev_embeddings_rerun_*.json"))
    assert len(reruns) == 1
    assert "re-run" in capsys.readouterr().out


def test_compare_builds_one_index_per_candidate_and_reuses_it(stage2_project, capsys):
    draw_and_freeze()
    compare_embeddings.main([])
    assert sorted(path.name for path in rag_config.STAGE2_INDEX_DIR.iterdir()) == ["blind", "keyword"]
    first = capsys.readouterr().out
    assert first.count("Built the index") == 2
    compare_embeddings.main([])
    assert "Built the index" not in capsys.readouterr().out


# --- D31: the six set-ups --------------------------------------------------------------------


def test_the_baseline_needs_the_embedding_model_to_have_been_chosen(stage2_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    draw_and_freeze()
    assert baseline.main([]) == 2
    assert "rag.compare_embeddings" in capsys.readouterr().err
    assert llm.calls == []


def test_the_baseline_refuses_an_evaluation_set_changed_after_the_freeze(stage2_project, monkeypatch, capsys):
    llm = ready_for_baseline(monkeypatch)
    path = rag_config.EVALSET_PATH
    path.write_text(path.read_text().replace("What code", "Which code", 1), encoding="utf-8")
    assert baseline.main([]) == 2
    assert "eval_set.json" in capsys.readouterr().err
    assert llm.calls == []


def test_the_development_run_measures_six_set_ups_and_the_no_passages_control(stage2_project, monkeypatch, capsys):
    llm = ready_for_baseline(monkeypatch)
    capsys.readouterr()
    assert baseline.main([]) == 0
    saved = json.loads((rag_config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json").read_text())
    development, heldout = ids(drawn()["development"]), ids(drawn()["heldout"])

    assert saved["questions"] == "development" and saved["question_count"] == 6 and saved["k"] == 3
    assert list(saved["setups"]) == SETUPS
    for name in SETUPS:
        setup = saved["setups"][name]
        assert [row["question_id"] for row in setup["rows"]] == development, name
        assert setup["summary"]["questions"] == 6
        assert setup["summary"]["recall"]["3"] == 1.0, name  # the keyword stand-ins find every gold chunk
        assert setup["summary"]["answer_accuracy"] == 1.0, name
        assert all(len(row["shown"]) == 3 for row in setup["rows"])
    assert saved["closed_book"]["summary"] == {
        "questions": 6, "correct": 0, "answer_accuracy": 0.0,
        "answer_interval": saved["closed_book"]["summary"]["answer_interval"],
    }
    assert [row["question_id"] for row in saved["closed_book"]["rows"]] == development
    assert len(llm.calls) == 6 * 6 + 6  # six set-ups and the control, six questions each

    text = (rag_config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json").read_text()
    assert not any(f'"{question_id}"' in text for question_id in heldout)
    assert not (rag_config.STAGE2_RUNS_DIR / "stage2_baseline.json").exists()

    out = capsys.readouterr().out
    assert REMINDER not in out  # a development run is a rehearsal, not a measured run
    assert "development" in out and "runs/stage2_dev_baseline.json" in out
    for name in SETUPS:
        assert name in out


def test_the_run_file_says_exactly_what_was_measured_and_with_what(stage2_project, monkeypatch):
    ready_for_baseline(monkeypatch)
    baseline.main([])
    saved = json.loads((rag_config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json").read_text())
    assert saved["embedding"] == {"key": "keyword", "model": "toy/keyword", "revision": "rev-keyword", "query_prefix": "query: "}
    assert saved["reranker"] == {"model": "toy/reranker", "revision": "fake-reranker", "top_n": 5, "largest_pair_tokens": saved["reranker"]["largest_pair_tokens"]}
    assert 0 < saved["reranker"]["largest_pair_tokens"] <= 512
    assert saved["pins"]["ollama_version"] == FAKE_PINS["ollama_version"] and saved["pins"]["template_sha256"] == "fake"
    assert saved["frozen"] == json.loads(rag_config.EVALSET_MANIFEST_PATH.read_text())["sha256"]
    assert saved["collection"] == {"paragraphs": 12, "chunks": 12}
    assert saved["settings"]["bm25"] == {"k1": 1.2, "b": 0.75}
    assert saved["settings"]["fusion"] == {"constant": 60, "depth": 100}
    assert saved["settings"]["recall_at"] == [1, 3, 5, 10] and saved["settings"]["mrr_cutoff"] == 10
    assert saved["embedding_decision_sha256"]
    names = [comparison["name"] for comparison in saved["comparisons"]]
    assert names == [
        "hybrid search: hybrid against dense",
        "hybrid search, both reranked: hybrid+rerank against dense+rerank",
        "reranker on dense",
        "reranker on bm25",
        "reranker on hybrid",
    ]
    for comparison in saved["comparisons"]:
        assert set(comparison) == {"name", "without", "with", "k", "recall", "answers"}
        assert sum(comparison["answers"].values()) == 6
    assert [(comparison["without"], comparison["with"]) for comparison in saved["comparisons"]] == [
        ("dense", "hybrid"),
        ("dense+rerank", "hybrid+rerank"),
        ("dense", "dense+rerank"),
        ("bm25", "bm25+rerank"),
        ("hybrid", "hybrid+rerank"),
    ]


def test_the_baseline_puts_the_chosen_models_query_prefix_in_front_of_every_question(stage2_project, monkeypatch):
    made = record_embedders(monkeypatch)
    ready_for_baseline(monkeypatch)
    made["toy/keyword"].seen.clear()
    baseline.main([])
    questions = [row["question"] for row in drawn()["development"]]
    asked = [text for text in made["toy/keyword"].seen if "What" in text]
    assert asked and set(asked) == {f"query: {q}" for q in questions}


def test_the_set_ups_really_differ_when_the_embedding_model_is_poor(stage2_project, monkeypatch):
    ready_for_baseline(monkeypatch, margin=100)  # the blind model stays
    baseline.main([])
    saved = json.loads((rag_config.STAGE2_RUNS_DIR / "stage2_dev_baseline.json").read_text())
    assert saved["embedding"]["key"] == "blind"
    summaries = {name: saved["setups"][name]["summary"] for name in SETUPS}
    assert summaries["bm25"]["recall"]["1"] == 1.0
    assert summaries["dense"]["recall"]["1"] < 1.0
    assert summaries["dense"]["answer_accuracy"] < summaries["bm25"]["answer_accuracy"]
    assert summaries["dense+rerank"]["found"]["3"] >= summaries["dense"]["found"]["3"]
    hybrid_against_dense, _, reranker_on_dense = saved["comparisons"][:3]
    assert hybrid_against_dense["recall"]["lost"] == 0 and hybrid_against_dense["recall"]["gained"] > 0
    assert reranker_on_dense["recall"]["lost"] == 0  # the stand-in reranker can only lift the right chunk
    assert reranker_on_dense["answers"]["lost"] == 0


def test_a_development_run_can_be_repeated_and_replaces_itself(stage2_project, monkeypatch, capsys):
    ready_for_baseline(monkeypatch)
    baseline.main([])
    baseline.main([])
    assert [path.name for path in rag_config.STAGE2_RUNS_DIR.glob("stage2_dev_baseline*.json")] == ["stage2_dev_baseline.json"]


def test_the_held_out_run_is_a_measured_run_and_is_recorded_once(stage2_project, monkeypatch, capsys):
    ready_for_baseline(monkeypatch)
    capsys.readouterr()
    assert baseline.main(["--questions", "heldout"]) == 0
    recorded_path = rag_config.STAGE2_RUNS_DIR / "stage2_baseline.json"
    recorded = recorded_path.read_text()
    saved = json.loads(recorded)
    development, heldout = ids(drawn()["development"]), ids(drawn()["heldout"])

    assert saved["questions"] == "heldout"
    assert [row["question_id"] for row in saved["setups"]["dense"]["rows"]] == heldout
    assert not any(f'"{question_id}"' in recorded for question_id in development)
    assert saved["machine_state_at_start"]["pressure_level"] == 1
    assert saved["memory"]["total_ram_bytes"] == 8 * 1024**3 and saved["memory"]["samples"] >= 2
    out = capsys.readouterr().out
    assert out.startswith(REMINDER)
    assert "runs/stage2_baseline.json" in out

    assert baseline.main(["--questions", "heldout"]) == 0
    assert recorded_path.read_text() == recorded
    assert len(list(rag_config.STAGE2_RUNS_DIR.glob("stage2_baseline_rerun_*.json"))) == 1
    assert "re-run" in capsys.readouterr().out


def test_an_unknown_set_of_questions_is_refused(stage2_project, monkeypatch):
    ready_for_baseline(monkeypatch)
    with pytest.raises(SystemExit):
        baseline.main(["--questions", "everything"])


# --- the report ------------------------------------------------------------------------------


def test_the_report_before_the_held_out_run_says_it_has_not_been_made(stage2_project, monkeypatch, capsys):
    ready_for_baseline(monkeypatch)
    assert report2.main([]) == 0
    report = rag_config.STAGE2_REPORT_PATH.read_text()
    assert "# Stage 2 report" in report
    assert "The held-out run has not been made yet" in report
    assert "keyword replaces blind" in report
    assert "| blind |" in report and "| keyword |" in report


def test_the_report_after_the_held_out_run_has_every_set_up_and_the_control(stage2_project, monkeypatch, capsys):
    ready_for_baseline(monkeypatch)
    baseline.main(["--questions", "heldout"])
    assert report2.main([]) == 0
    report = rag_config.STAGE2_REPORT_PATH.read_text()
    assert "The held-out run has not been made yet" not in report
    for name in SETUPS:
        assert f"| {name} |" in report
    assert "With no passages" in report and "0 of 6" in report
    assert "6 of 6" in report
    assert "gained" in report and "lost" in report
    assert "Limits of these numbers" in report
    assert "fake-reranker" in report and "rev-keyword" in report


def test_the_report_says_so_when_the_machine_was_under_memory_pressure(stage2_project, monkeypatch, capsys):
    ready_for_baseline(monkeypatch)
    baseline.main(["--questions", "heldout"])
    report2.main([])
    calm = rag_config.STAGE2_REPORT_PATH.read_text()
    assert "less reliable" not in calm
    assert "held-out questions" in calm and "heldout questions" not in calm

    path = rag_config.STAGE2_RUNS_DIR / "stage2_baseline.json"
    run = json.loads(path.read_text())
    run["memory"]["highest_pressure_level"] = 2
    run["memory"]["peak_swap_used_bytes"] = 11 * 1024**3
    path.write_text(json.dumps(run), encoding="utf-8")
    report2.main([])
    pressed = rag_config.STAGE2_REPORT_PATH.read_text()
    assert "less reliable" in pressed
    assert "Peak swap in use: 11.00 GB" in pressed


def test_the_report_needs_the_embedding_comparison(stage2_project, capsys):
    assert report2.main([]) == 2
    assert "rag.compare_embeddings" in capsys.readouterr().err
