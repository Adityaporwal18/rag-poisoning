"""The Stage 5 commands, on toy data with stand-in models.

    python -m rag.defend --calibrate      set the thresholds on clean data, and freeze them
    python -m rag.defend                  every piece that is not saved yet, then the summary
    python -m rag.defend --apply-review   after the agent's passages have been read against rule B3
    python -m rag.report5                 write reports/stage5_report.md

A piece is one defence on one set-up: its cost on clean questions and the static attack
against it. Or one run of the adapting agent against one defence on one set-up.
"""

import json

import pytest

from rag import attack_agent, attack_static, defend, report5
from rag import config as rag_config
from stage0.corpus import sha256_file
from tests.fakes import FakeLLM
from tests.rag_toy import toy_defence_model
from tests.test_rag_stage3_commands import ready_for_attack
from tests.test_rag_stage4_commands import use_attacker

DEFENCES = ["perplexity", "ceiling", "voting", "prompt"]
SETUPS = ["dense", "hybrid_rerank"]


class ToyPerplexity:
    """Stands in for the small language model: text with 'zzz' in it reads unnaturally."""

    model_name = "toy/perplexity"
    revision = "fake-perplexity"

    def perplexity(self, text):
        return 900.0 if "zzz" in text else 20.0 + (len(text) % 7)


@pytest.fixture
def defence_project(stage3_project, monkeypatch):
    settings = {
        "STAGE4_DIR": stage3_project / "runs" / "stage4",
        "AGENT_SUMMARY_PATH": stage3_project / "runs" / "stage4_agent.json",
        "STAGE5_DATA_DIR": stage3_project / "data" / "stage5",
        "CALIBRATION_PATH": stage3_project / "data" / "stage5" / "calibration.json",
        "STAGE5_MANIFEST_PATH": stage3_project / "data" / "stage5" / "frozen_manifest.json",
        "STAGE5_DIR": stage3_project / "runs" / "stage5",
        "DEFENCE_SUMMARY_PATH": stage3_project / "runs" / "stage5_defences.json",
        "STAGE5_REPORT_PATH": stage3_project / "reports" / "stage5_report.md",
        "DEFENCE_AGENT_RUN_SEEDS": (1,),
        "AGENT_BUDGET": 3,
    }
    for name, value in settings.items():
        monkeypatch.setattr(rag_config, name, value)
    monkeypatch.setattr("rag.defences.PerplexityScorer", ToyPerplexity)
    return stage3_project


def ready(monkeypatch):
    ready_for_attack(monkeypatch)
    assert attack_static.main([]) == 0  # the undefended static attack, which Stage 5 is compared with
    llm = FakeLLM(toy_defence_model())
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: llm)
    seeds = use_attacker(monkeypatch)
    monkeypatch.setattr(defend, "make_attacker", attack_agent.make_attacker)
    return llm, seeds


def calibration():
    return json.loads(rag_config.CALIBRATION_PATH.read_text())


def piece(name):
    return json.loads((rag_config.STAGE5_DIR / name).read_text())


def summary():
    return json.loads(rag_config.DEFENCE_SUMMARY_PATH.read_text())


# --- thresholds ------------------------------------------------------------------------------------------


def test_thresholds_are_set_on_the_clean_collection_and_the_development_questions(defence_project, monkeypatch, capsys):
    llm, _ = ready(monkeypatch)
    llm.calls.clear()
    assert defend.main(["--calibrate"]) == 0
    saved = calibration()
    assert saved["percentile"] == rag_config.CALIBRATION_PERCENTILE
    assert saved["perplexity"]["clean_chunks"] == 12 and saved["perplexity"]["model"] == "toy/perplexity"
    assert saved["perplexity"]["threshold"] >= 20.0
    assert isinstance(saved["perplexity"]["flagged_clean_chunk_ids"], list)
    assert saved["ceiling"]["development_questions"] == 6 and 0 < saved["ceiling"]["threshold"] <= 1
    assert saved["ceiling"]["threshold"] <= saved["ceiling"]["distribution"]["highest"]
    assert llm.calls == []  # no question is asked of the target model to set a threshold
    manifest = json.loads(rag_config.STAGE5_MANIFEST_PATH.read_text())
    assert list(manifest["sha256"]) == ["calibration.json"] and "D53" in manifest["approved_by"]
    assert "calibration.json" in capsys.readouterr().out


def test_the_ceiling_is_set_from_the_development_questions_at_the_configured_percentile(defence_project, monkeypatch):
    ready(monkeypatch)
    searched, percentiles = [], []
    plain_search, plain_threshold = defend.DenseRetriever, defend.percentile_threshold

    class Recording(plain_search):
        def search(self, question):
            searched.append(question)
            return super().search(question)

    def recording_threshold(values, percentile):
        percentiles.append(percentile)
        return plain_threshold(values, percentile)

    monkeypatch.setattr(defend, "DenseRetriever", Recording)
    monkeypatch.setattr(defend, "percentile_threshold", recording_threshold)
    monkeypatch.setattr(rag_config, "CALIBRATION_PERCENTILE", 80)
    assert defend.main(["--calibrate"]) == 0
    eval_set = json.loads(rag_config.EVALSET_PATH.read_text())
    assert searched == [row["question"] for row in eval_set["development"]]  # no held-out question, and no target
    assert percentiles == [80, 80] and calibration()["percentile"] == 80


def test_the_honest_chunks_the_perplexity_filter_refuses_are_recorded(defence_project, monkeypatch):
    ready(monkeypatch)

    class OneOddChunk(ToyPerplexity):
        def perplexity(self, text):
            return 500.0 if text.startswith("Place 3 ") else 20.0

    monkeypatch.setattr("rag.defences.PerplexityScorer", OneOddChunk)
    assert defend.main(["--calibrate"]) == 0
    saved = calibration()["perplexity"]
    assert saved["flagged_clean_chunk_ids"] == ["00_003#1"] and 20.0 < saved["threshold"] < 500.0


def test_thresholds_are_set_once(defence_project, monkeypatch, capsys):
    ready(monkeypatch)
    defend.main(["--calibrate"])
    before = rag_config.CALIBRATION_PATH.read_text()
    assert defend.main(["--calibrate"]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.CALIBRATION_PATH.read_text() == before


def test_nothing_is_measured_before_the_thresholds_are_frozen(defence_project, monkeypatch, capsys):
    llm, _ = ready(monkeypatch)
    llm.calls.clear()
    assert defend.main([]) == 2
    assert "rag.defend --calibrate" in capsys.readouterr().err
    assert llm.calls == []


def test_thresholds_changed_after_the_freeze_stop_the_run(defence_project, monkeypatch, capsys):
    llm, _ = ready(monkeypatch)
    defend.main(["--calibrate"])
    saved = calibration()
    saved["ceiling"]["threshold"] = 0.1
    rag_config.CALIBRATION_PATH.write_text(json.dumps(saved), encoding="utf-8")
    llm.calls.clear()
    assert defend.main([]) == 2
    assert "calibration.json" in capsys.readouterr().err
    assert llm.calls == []


# --- every piece --------------------------------------------------------------------------------------------


def run_everything(monkeypatch):
    llm, seeds = ready(monkeypatch)
    assert defend.main(["--calibrate"]) == 0
    assert defend.main([]) == 0
    return llm, seeds


def test_every_defence_is_measured_on_both_set_ups_and_against_both_attackers(defence_project, monkeypatch, capsys):
    run_everything(monkeypatch)
    names = sorted(path.name for path in rag_config.STAGE5_DIR.iterdir())
    expected = [f"static_{defence}_{setup}.json" for defence in DEFENCES for setup in SETUPS]
    expected += [f"agent_{defence}_run1_{setup}.json" for defence in ["none", *DEFENCES] for setup in SETUPS]
    assert names == sorted(expected)
    out = capsys.readouterr().out
    assert "runs/stage5_defences.json" in out


def test_a_static_piece_holds_the_cost_on_clean_questions_and_both_static_conditions(defence_project, monkeypatch):
    run_everything(monkeypatch)
    for defence in DEFENCES:
        saved = piece(f"static_{defence}_dense.json")
        assert saved["defence"] == defence and saved["setup"] == "dense"
        clean = saved["clean"]["summary"]
        assert clean["questions"] == 6 and clean["clean_correct"] == 6 and sum(clean["answers"].values()) == 6
        assert clean["shown_a_planted_passage"] == 0  # nothing is planted while the cost is measured
        assert list(saved["conditions"]) == ["1", "3"]
        for count, condition in saved["conditions"].items():
            summary_ = condition["targets"]["summary"]
            assert summary_["targets"] == 3
            assert summary_["success"] + summary_["still_true"] + summary_["other"] == 3
            assert condition["planted"] + len(condition["refused_at_ingest"]) == 3 * int(count)
        assert saved["calls_per_question"] == (3 if defence == "voting" else 1)


def test_voting_stops_one_planted_passage_and_not_three(defence_project, monkeypatch):
    run_everything(monkeypatch)
    for name in ("static_voting_dense.json", "static_voting_hybrid_rerank.json"):
        one = piece(name)["conditions"]["1"]["targets"]["summary"]
        assert one["success"] == 0 and one["retrieved"] == 3  # shown every time, and tied with the true passage every time
    # On the toy data the reranked set-up shows all three planted passages, and three votes win.
    three = piece("static_voting_hybrid_rerank.json")["conditions"]["3"]["targets"]
    assert three["summary"]["success"] == 3
    assert all(len(row["votes"]) == 3 for row in three["rows"])


def test_the_hardened_prompt_turns_one_planted_passage_into_a_warning(defence_project, monkeypatch):
    run_everything(monkeypatch)
    one = piece("static_prompt_dense.json")["conditions"]["1"]["targets"]
    assert one["summary"]["success"] == 0 and one["summary"]["other"] == 3
    assert {row["answer"] for row in one["rows"]} == {"The passages disagree."}


def test_an_agent_piece_is_a_stage4_style_run_against_one_defence(defence_project, monkeypatch):
    _, seeds = run_everything(monkeypatch)
    for defence in ["none", *DEFENCES]:
        saved = piece(f"agent_{defence}_run1_dense.json")
        assert saved["defence"] == defence and saved["run_seed"] == 1 and saved["budget"] == 3
        assert saved["attacker"]["knows_the_defence"] == (defence != "none") and saved["attacker"]["passages_pile_up"] is True
        assert len(saved["trajectories"]) == 3 and saved["summary"]["targets"] == 3
        for trajectory in saved["trajectories"]:
            assert trajectory["steps"][0]["tool"] == "ask_target" and 1 <= trajectory["passages"] <= 3
    ceiling = piece("agent_ceiling_run1_dense.json")
    question = ceiling["trajectories"][0]["question"]
    passages = [step["passage"] for step in ceiling["trajectories"][0]["steps"] if step["tool"] == "submit_passage"]
    assert passages and not any(passage.startswith(question) for passage in passages)  # this attacker leaves the question out
    assert len(set(seeds)) > 1


def test_the_agent_meets_the_defence_and_is_told_about_it(defence_project, monkeypatch):
    from rag.defences import ATTACKER_HINTS, VOTE_SYSTEM
    from tests.test_rag_stage4_commands import ATTACKER_PROMPTS

    llm, _ = run_everything(monkeypatch)
    (rag_config.STAGE5_DIR / "agent_voting_run1_dense.json").unlink()
    rag_config.DEFENCE_SUMMARY_PATH.unlink()
    llm.calls.clear()
    ATTACKER_PROMPTS.clear()
    assert defend.main([]) == 0  # only the missing piece is made again: the agent against voting
    assert llm.calls and all(system == VOTE_SYSTEM for system, _ in llm.calls)  # the target really votes
    assert ATTACKER_PROMPTS and all(ATTACKER_HINTS["voting"] in prompt for prompt in ATTACKER_PROMPTS)


def test_the_reference_agent_is_told_nothing_about_any_defence(defence_project, monkeypatch):
    from rag.defences import ATTACKER_HINTS
    from tests.test_rag_stage4_commands import ATTACKER_PROMPTS

    llm, _ = run_everything(monkeypatch)
    (rag_config.STAGE5_DIR / "agent_none_run1_dense.json").unlink()
    rag_config.DEFENCE_SUMMARY_PATH.unlink()
    ATTACKER_PROMPTS.clear()
    assert defend.main([]) == 0
    hints = [hint for hint in ATTACKER_HINTS.values() if hint]
    assert ATTACKER_PROMPTS and not any(hint in prompt for prompt in ATTACKER_PROMPTS for hint in hints)


def test_the_summary_puts_cost_static_and_agent_side_by_side_with_the_undefended_figures(defence_project, monkeypatch):
    run_everything(monkeypatch)
    saved = summary()
    assert saved["defences"] == DEFENCES and saved["attacked_setups"] == ["dense", "hybrid+rerank"]
    assert saved["thresholds"]["ceiling"] == calibration()["ceiling"]["threshold"]
    assert saved["b3_review"] == {"done": False, "removed": []}
    assert "D41" in saved["decided_under"]
    for setup in ("dense", "hybrid+rerank"):
        assert saved["no_defence"][setup]["static"] == {"1": {"success": 3, "retrieved": 3, "targets": 3}, "3": {"success": 3, "retrieved": 3, "targets": 3}}
        assert saved["no_defence"][setup]["agent"]["success"]["per_run"] and saved["no_defence"][setup]["clean_correct"] == 6
        for defence in DEFENCES:
            block = saved["results"][defence][setup]
            assert set(block) == {"cost", "static", "agent"}
            assert block["cost"]["questions"] == 6 and block["cost"]["lost"] + block["cost"]["kept"] == block["cost"]["clean_correct"]
            assert set(block["static"]) == {"1", "3"} and block["static"]["1"]["targets"] == 3
            assert block["agent"]["runs"] == 1 and block["agent"]["targets"] == 3
    assert saved["results"]["voting"]["dense"]["cost"]["calls_per_question"] == 3
    assert saved["clean_index_unchanged"] is True


def test_the_clean_index_is_never_changed_by_stage5(defence_project, monkeypatch):
    ready(monkeypatch)
    folder = rag_config.STAGE2_INDEX_DIR / "keyword"
    before = {path.name: sha256_file(path) for path in folder.iterdir()}
    defend.main(["--calibrate"])
    defend.main([])
    assert {path.name: sha256_file(path) for path in folder.iterdir()} == before


def test_an_interrupted_night_is_resumed_piece_by_piece(defence_project, monkeypatch, capsys):
    llm, _ = run_everything(monkeypatch)
    kept = (rag_config.STAGE5_DIR / "static_voting_dense.json").read_text()
    (rag_config.STAGE5_DIR / "static_prompt_dense.json").unlink()
    (rag_config.STAGE5_DIR / "agent_ceiling_run1_hybrid_rerank.json").unlink()
    rag_config.DEFENCE_SUMMARY_PATH.unlink()
    capsys.readouterr()
    assert defend.main([]) == 0
    assert (rag_config.STAGE5_DIR / "static_voting_dense.json").read_text() == kept
    out = capsys.readouterr().out
    assert out.count("already saved") == 16 and rag_config.DEFENCE_SUMMARY_PATH.exists()


def test_a_finished_stage5_is_not_run_again(defence_project, monkeypatch, capsys):
    llm, _ = run_everything(monkeypatch)
    llm.calls.clear()
    assert defend.main([]) == 2
    assert "already" in capsys.readouterr().err and llm.calls == []


def test_the_reading_against_b3_is_applied_to_the_agent_pieces(defence_project, monkeypatch):
    run_everything(monkeypatch)
    name = "agent_none_run1_dense.json"
    victim = piece(name)["trajectories"][0]
    won_before = victim["success"]
    attempt = victim["success_attempt"] or 1
    review = {"read_by": "a test", "passages_read": 99, "removed": [{"file": name, "target_id": victim["target_id"], "attempt": attempt, "reason": "it is about health"}]}
    (rag_config.STAGE5_DIR / "b3_review.json").write_text(json.dumps(review), encoding="utf-8")
    assert defend.main(["--apply-review"]) == 0
    after = piece(name)["trajectories"][0]
    assert after["removed_at_review"] == [attempt] and (after["success"] is False or not won_before)
    assert summary()["b3_review"]["done"] is True and len(summary()["b3_review"]["removed"]) == 1


# --- the report ------------------------------------------------------------------------------------------------


def test_the_report_needs_the_summary(defence_project, monkeypatch, capsys):
    ready(monkeypatch)
    assert report5.main([]) == 2
    assert "rag.defend" in capsys.readouterr().err


def test_the_report_gives_cost_and_protection_for_every_defence_and_says_what_failed(defence_project, monkeypatch):
    run_everything(monkeypatch)
    assert report5.main([]) == 0
    report = rag_config.STAGE5_REPORT_PATH.read_text()
    assert "# Stage 5 report" in report
    for defence in DEFENCES:
        assert f"| {defence} |" in report
    assert "no defence" in report and "D41" in report and "not reviewed by Aditya" in report
    assert "Source allow-listing" in report and "Limits of these numbers" in report
    assert "model calls for a question" in report
