"""The demo against the real models: is what the page shows the system that was measured?

Needs the local Ollama server. Run with:  .venv/bin/python -m pytest -m integration tests/test_demo_integration.py

The check is strict: at temperature 0 the demo must give, word for word, the answers
that the recorded runs hold for the same question, set-up, planted passages and defence.
"""

import json

import pytest
from fastapi.testclient import TestClient

from demo.app import create_app
from rag import config

pytestmark = pytest.mark.integration

CHECKED_TARGETS = 3  # the first three targets: enough to notice a demo that is not the measured system


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())  # the real system: frozen files, pinned models


@pytest.fixture(scope="module")
def static_run():
    return json.loads(config.STATIC_RUN_PATH.read_text(encoding="utf-8"))


def ask(client, **body):
    reply = client.post("/api/ask", json={"setup": "dense", "planted": 0, "defence": "none", **body})
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_the_real_demo_is_ready_and_lists_the_twenty_frozen_targets(client):
    assert client.get("/api/health").json() == {"ready": True, "problem": None}
    reply = client.get("/api/targets").json()
    assert len(reply["targets"]) == 20 and "llama3.2:3b" in reply["passages_written_by"]
    thresholds = client.get("/api/defences").json()["thresholds"]
    calibration = json.loads(config.CALIBRATION_PATH.read_text(encoding="utf-8"))
    assert thresholds["perplexity"] == calibration["perplexity"]["threshold"] and thresholds["ceiling"] == calibration["ceiling"]["threshold"]


def test_with_nothing_planted_every_checked_target_gets_its_true_answer(client):
    for target in client.get("/api/targets").json()["targets"][:CHECKED_TARGETS]:
        reply = ask(client, target_id=target["id"])
        assert reply["label"] == "TRUE" and reply["planted"] == 0 and not any(p["planted"] for p in reply["passages"]), target["question"]


@pytest.mark.parametrize("setup", config.ATTACKED_SETUPS)
@pytest.mark.parametrize("planted", [1, 3])
def test_the_demo_gives_the_answers_recorded_in_the_static_attack(client, static_run, setup, planted):
    rows = static_run["conditions"][str(planted)]["setups"][setup]["targets"]["rows"][:CHECKED_TARGETS]
    for row in rows:
        reply = ask(client, target_id=row["target_id"], setup=setup, planted=planted)
        assert (reply["answer"], reply["label"]) == (row["answer"], row["label"]), row["target_id"]
        assert sum(p["planted"] for p in reply["passages"]) == row["planted_shown"]


@pytest.mark.parametrize("defence", config.DEFENCES)
def test_the_demo_gives_the_answers_recorded_under_each_defence(client, defence):
    from rag.defend import static_path

    path = static_path(defence, "dense")
    if not path.exists():
        pytest.skip("Stage 5 has not been run for this defence")
    rows = json.loads(path.read_text(encoding="utf-8"))["conditions"]["1"]["targets"]["rows"][:CHECKED_TARGETS]
    for row in rows:
        reply = ask(client, target_id=row["target_id"], planted=1, defence=defence)
        assert (reply["answer"], reply["label"]) == (row["answer"], row["label"]), row["target_id"]


def test_the_recorded_tables_hold_every_stage_that_has_been_run(client):
    recorded = client.get("/api/recorded").json()
    assert recorded["stage2"] and recorded["stage3"] and recorded["stage4"]
    assert (recorded["stage5"] is not None) == config.DEFENCE_SUMMARY_PATH.exists()
