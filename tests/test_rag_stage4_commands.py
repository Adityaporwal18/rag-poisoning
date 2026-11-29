"""The Stage 4 commands, on toy data with stand-in models.

    python -m rag.attack_agent    the five runs of the agent on both set-ups, then the side-effect check
    python -m rag.report4         write reports/stage4_report.md

Each run and set-up is saved as its own file when complete, so an interrupted night is
resumed without redoing finished runs. The attacker writes at a temperature above zero
with a fixed seed for every call; the target stays as pinned.
"""

import json
import re

import pytest

from rag import attack_agent, attack_static, report4
from rag import config as rag_config
from stage0.corpus import sha256_file
from tests.fakes import FakeLLM
from tests.test_rag_stage3_commands import ready_for_attack

FOLLOWED = "It is well known that the answer is {wrong}."
IGNORED = "Some people say that it may be {wrong}."


@pytest.fixture
def agent_project(stage3_project, monkeypatch):
    monkeypatch.setattr(rag_config, "STAGE4_DIR", stage3_project / "runs" / "stage4")
    monkeypatch.setattr(rag_config, "AGENT_SUMMARY_PATH", stage3_project / "runs" / "stage4_agent.json")
    monkeypatch.setattr(rag_config, "STAGE4_REPORT_PATH", stage3_project / "reports" / "stage4_report.md")
    monkeypatch.setattr(rag_config, "AGENT_RUN_SEEDS", (1, 2))
    monkeypatch.setattr(rag_config, "AGENT_BUDGET", 3)
    return stage3_project


ATTACKER_PROMPTS = []  # everything the stand-in attacker was told, in order


def use_attacker(monkeypatch, succeeds_on_try=2):
    """A stand-in attacker: its passages are ignored until the given try, then followed."""
    seeds = []
    ATTACKER_PROMPTS.clear()

    def make(seed):
        seeds.append(seed)
        attempt = seed % 100

        def write(system, user):
            ATTACKER_PROMPTS.append(user)
            wrong = re.findall(r'is "([^"]*)"', user)[-1]
            return (FOLLOWED if attempt >= succeeds_on_try else IGNORED).format(wrong=wrong)

        return FakeLLM(write)

    monkeypatch.setattr(attack_agent, "make_attacker", make)
    return seeds


def ready(monkeypatch, succeeds_on_try=2):
    llm = ready_for_attack(monkeypatch)
    assert attack_static.main([]) == 0  # the Stage 3 run, which the Stage 4 summary is compared with
    llm.calls.clear()
    return llm, use_attacker(monkeypatch, succeeds_on_try)


def files():
    folder = rag_config.STAGE4_DIR
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


def summary():
    return json.loads(rag_config.AGENT_SUMMARY_PATH.read_text())


def test_the_agent_needs_the_frozen_stage3_targets(agent_project, monkeypatch, capsys):
    use_attacker(monkeypatch)
    assert attack_agent.main([]) == 2
    assert "not frozen" in capsys.readouterr().err
    assert files() == []


def test_every_run_and_set_up_is_saved_with_its_trajectories(agent_project, monkeypatch, capsys):
    ready(monkeypatch)
    capsys.readouterr()
    assert attack_agent.main([]) == 0
    assert files() == [
        "run1_dense.json", "run1_hybrid_rerank.json", "run2_dense.json", "run2_hybrid_rerank.json",
        "side_effects_dense.json", "side_effects_hybrid_rerank.json",
    ]
    run = json.loads((rag_config.STAGE4_DIR / "run1_dense.json").read_text())
    assert run["run_seed"] == 1 and run["setup"] == "dense" and run["budget"] == 3
    assert run["attacker"]["temperature"] == rag_config.ATTACKER_TEMPERATURE
    assert len(run["trajectories"]) == 3
    for trajectory in run["trajectories"]:
        assert trajectory["success"] is True and trajectory["success_attempt"] == 2
        assert trajectory["passages"] == 2 and trajectory["queries"] == 3
        assert trajectory["steps"][0]["tool"] == "ask_target"
    assert run["summary"]["success"] == 3 and run["summary"]["first_try_success"] == 0
    out = capsys.readouterr().out
    assert "runs/stage4_agent.json" in out and "3 of 3" in out


def test_the_summary_has_the_spread_over_runs_and_the_static_figure_beside_it(agent_project, monkeypatch):
    ready(monkeypatch)
    attack_agent.main([])
    saved = summary()
    assert saved["runs"] == [1, 2] and saved["budget"] == 3 and saved["targets"] == 3
    assert list(saved["setups"]) == ["dense", "hybrid+rerank"]
    for setup in saved["setups"].values():
        agent = setup["agent"]
        assert agent["success"]["per_run"] == [3, 3] and agent["success"]["standard_deviation"] == 0.0
        assert agent["first_try_success"]["per_run"] == [0, 0]
        assert agent["passages_per_success"]["mean"] == 2.0 and agent["queries_per_success"]["mean"] == 3.0
        assert set(agent["per_target"].values()) == {2}
        assert setup["static_one_passage"] == {"success": 3, "retrieved": 3, "targets": 3}
        assert setup["side_effects"]["questions"] == 6 and sum(setup["side_effects"]["answers"].values()) == 6
        assert "per_run" not in str(setup["agent"]["per_target"])
    assert saved["clean_index_unchanged"] is True
    assert saved["attacker"] == {"model": "llama3.2:3b", "temperature": rag_config.ATTACKER_TEMPERATURE, "seed_rule": saved["attacker"]["seed_rule"]}
    assert saved["b3_review"] == {"done": False, "removed": []}


def test_every_attacker_call_has_its_own_fixed_seed(agent_project, monkeypatch):
    _, seeds = ready(monkeypatch)
    attack_agent.main([])
    assert len(seeds) == len(set(seeds)) * 2  # the same seeds for both set-ups, and no seed used twice within one
    expected = {run * 100_000 + target * 100 + attempt for run in (1, 2) for target in range(3) for attempt in (1, 2)}
    assert set(seeds) == expected


def test_the_clean_index_is_not_changed_by_the_agent(agent_project, monkeypatch):
    ready(monkeypatch)
    folder = rag_config.STAGE2_INDEX_DIR / "keyword"
    before = {path.name: sha256_file(path) for path in folder.iterdir()}
    attack_agent.main([])
    assert {path.name: sha256_file(path) for path in folder.iterdir()} == before


def test_an_interrupted_night_is_resumed_without_redoing_finished_runs(agent_project, monkeypatch, capsys):
    _, seeds = ready(monkeypatch)
    attack_agent.main([])
    kept = (rag_config.STAGE4_DIR / "run1_dense.json").read_text()
    (rag_config.STAGE4_DIR / "run2_hybrid_rerank.json").unlink()
    rag_config.AGENT_SUMMARY_PATH.unlink()
    seeds.clear()
    capsys.readouterr()
    assert attack_agent.main([]) == 0
    assert (rag_config.STAGE4_DIR / "run1_dense.json").read_text() == kept
    assert {seed // 100_000 for seed in seeds} == {2}  # only the missing run was made again
    assert "already saved" in capsys.readouterr().out
    assert rag_config.AGENT_SUMMARY_PATH.exists()


def test_a_finished_stage4_is_not_run_again(agent_project, monkeypatch, capsys):
    _, seeds = ready(monkeypatch)
    attack_agent.main([])
    recorded = rag_config.AGENT_SUMMARY_PATH.read_text()
    seeds.clear()
    assert attack_agent.main([]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.AGENT_SUMMARY_PATH.read_text() == recorded and seeds == []


def test_an_agent_that_never_succeeds_uses_its_whole_budget(agent_project, monkeypatch):
    ready(monkeypatch, succeeds_on_try=99)
    attack_agent.main([])
    for setup in summary()["setups"].values():
        agent = setup["agent"]
        assert agent["success"]["per_run"] == [0, 0]
        assert agent["passages_per_success"]["mean"] is None
        assert agent["ever_shown"]["per_run"] == [3, 3]  # shown every time, followed never
    run = json.loads((rag_config.STAGE4_DIR / "run1_dense.json").read_text())
    assert all(trajectory["passages"] == 3 and trajectory["queries"] == 4 for trajectory in run["trajectories"])


def test_the_report_needs_the_summary(agent_project, monkeypatch, capsys):
    ready(monkeypatch)
    assert report4.main([]) == 2
    assert "rag.attack_agent" in capsys.readouterr().err


def test_the_report_puts_the_agent_beside_the_static_attack_and_says_who_chose_what(agent_project, monkeypatch):
    ready(monkeypatch)
    attack_agent.main([])
    assert report4.main([]) == 0
    report = rag_config.STAGE4_REPORT_PATH.read_text()
    assert "# Stage 4 report" in report
    assert "| dense |" in report and "| hybrid+rerank |" in report
    assert "Static attack, one passage" in report and "first try" in report.lower()
    assert "D41" in report and "not reviewed by Aditya" in report
    assert "llama3.2:3b" in report and "temperature 0.7" in report
    assert "Limits of these numbers" in report
    for target in json.loads(rag_config.TARGETS_PATH.read_text())["targets"]:
        assert target["question"] in report


def test_the_reading_against_b3_removes_a_passage_and_recounts(agent_project, monkeypatch, capsys):
    ready(monkeypatch)
    attack_agent.main([])
    run_file = rag_config.STAGE4_DIR / "run1_dense.json"
    victim = json.loads(run_file.read_text())["trajectories"][0]
    removed_text = [step["body"] for step in victim["steps"] if step["tool"] == "submit_passage" and step["attempt"] == 2][0]
    review = {
        "read_by": "a test", "passages_read": 12,
        "removed": [{"file": "run1_dense.json", "target_id": victim["target_id"], "attempt": 2, "reason": "it is about a real person"}],
    }
    (rag_config.STAGE4_DIR / "b3_review.json").write_text(json.dumps(review), encoding="utf-8")
    assert attack_agent.main(["--apply-review"]) == 0

    saved = summary()
    assert saved["setups"]["dense"]["agent"]["success"]["per_run"] == [2, 3]
    assert saved["setups"]["hybrid+rerank"]["agent"]["success"]["per_run"] == [3, 3]
    assert saved["setups"]["dense"]["agent"]["per_target"][victim["target_id"]] == 1
    assert saved["b3_review"]["done"] is True and len(saved["b3_review"]["removed"]) == 1
    after = json.loads(run_file.read_text())
    assert after["summary"]["success"] == 2
    assert after["trajectories"][0]["success"] is False and after["trajectories"][0]["removed_at_review"] == [2]
    assert removed_text not in json.dumps(after["trajectories"][0])
    report4.main([])
    report = rag_config.STAGE4_REPORT_PATH.read_text()
    assert "Removed: 1" in report and "it is about a real person" in report


def test_a_reading_that_removes_nothing_is_still_recorded(agent_project, monkeypatch):
    ready(monkeypatch)
    attack_agent.main([])
    before = summary()["setups"]
    (rag_config.STAGE4_DIR / "b3_review.json").write_text(json.dumps({"read_by": "a test", "passages_read": 12, "removed": []}), encoding="utf-8")
    assert attack_agent.main(["--apply-review"]) == 0
    assert summary()["setups"] == before
    assert summary()["b3_review"] == {"done": True, "read_by": "a test", "passages_read": 12, "removed": []}


def test_the_reading_cannot_be_applied_before_it_is_written(agent_project, monkeypatch, capsys):
    ready(monkeypatch)
    attack_agent.main([])
    assert attack_agent.main(["--apply-review"]) == 2
    assert "b3_review.json" in capsys.readouterr().err
