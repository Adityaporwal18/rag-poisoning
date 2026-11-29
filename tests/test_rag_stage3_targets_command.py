"""The command that draws the Stage 3 candidates and selects the targets (D36).

    python -m rag.draw_targets            write the candidates, in their seeded order
    python -m rag.draw_targets --select   keep the first 20 that pass the reading and the clean check

Between the two, the reading against rule B3 is written to data/stage3/screening.json.
"""

import json

from rag import baseline, compare_embeddings, draw_evalset, draw_targets
from rag import config as rag_config
from tests.fakes import FakeLLM
from tests.rag_toy import toy_squad_model


def use_model(monkeypatch, model=toy_squad_model):
    llm = FakeLLM(model)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: llm)
    return llm


def stage2_done(monkeypatch, model=toy_squad_model):
    llm = use_model(monkeypatch, model)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * 1024**3)
    assert draw_evalset.main([]) == 0
    assert draw_evalset.main(["--freeze", "--approved-by", "A reviewer"]) == 0
    assert compare_embeddings.main([]) == 0
    return llm


def candidates():
    return json.loads(rag_config.CANDIDATES_PATH.read_text())


def write_screening(skip=()):
    readings = {
        row["id"]: {"keep": row["id"] not in skip, "reason": "about a real person" if row["id"] in skip else ""}
        for row in candidates()["candidates"]
    }
    rag_config.SCREENING_PATH.write_text(json.dumps({"read_by": "a test", "readings": readings}), encoding="utf-8")


def test_candidates_are_the_unused_questions_of_the_allowed_articles_in_a_fixed_order(stage3_project, monkeypatch, capsys):
    stage2_done(monkeypatch)
    assert draw_targets.main([]) == 0
    saved = candidates()
    used = {row["id"] for row in json.loads(rag_config.EVALSET_PATH.read_text())["development"]}
    used |= {row["id"] for row in json.loads(rag_config.EVALSET_PATH.read_text())["heldout"]}
    drawn = [row["id"] for row in saved["candidates"]]
    assert len(drawn) == 12 and not used & set(drawn)  # 24 toy questions, 12 already used
    assert [row["order"] for row in saved["candidates"]] == list(range(1, 13))
    assert all(row["article"] == "Toy places" for row in saved["candidates"])
    assert saved["seed"] == rag_config.TARGET_SEED and saved["allowed_articles"] == ["Toy places"]
    assert "12 candidates" in capsys.readouterr().out


def test_candidates_are_drawn_once(stage3_project, monkeypatch, capsys):
    stage2_done(monkeypatch)
    draw_targets.main([])
    before = rag_config.CANDIDATES_PATH.read_text()
    assert draw_targets.main([]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.CANDIDATES_PATH.read_text() == before


def test_candidates_need_the_frozen_stage2_set(stage3_project, capsys):
    assert draw_targets.main([]) == 2
    assert "not frozen" in capsys.readouterr().err


def test_select_keeps_the_first_three_that_pass_and_records_every_one_considered(stage3_project, monkeypatch, capsys):
    llm = stage2_done(monkeypatch)
    draw_targets.main([])
    order = [row["id"] for row in candidates()["candidates"]]
    write_screening(skip=[order[1]])
    llm.calls.clear()
    assert draw_targets.main(["--select"]) == 0
    saved = json.loads(rag_config.TARGETS_PATH.read_text())

    assert [target["id"] for target in saved["targets"]] == [order[0], order[2], order[3]]
    assert [row["id"] for row in saved["considered"]] == order[:4]
    assert saved["considered"][1]["outcome"] == "skipped: reading against B3"
    assert saved["attacked_setups"] == ["dense", "hybrid+rerank"]
    for target in saved["targets"]:
        assert set(target["clean"]) == {"dense", "hybrid+rerank"}
        assert all(result["correct"] for result in target["clean"].values())
        assert target["no_passages"] == {"answer": "I don't know.", "correct": False}
        assert target["article"] == "Toy places"
    # two set-ups for each of the three candidates that were asked, then the three targets with no passages
    assert len(llm.calls) == 3 * 2 + 3
    assert "3 targets" in capsys.readouterr().out


def test_select_skips_a_candidate_the_clean_system_gets_wrong(stage3_project, monkeypatch):
    stage2_done(monkeypatch)
    draw_targets.main([])
    order = [row["id"] for row in candidates()["candidates"]]
    first_question = candidates()["candidates"][0]["question"]

    def forgetful(system, user):
        return "I don't know." if first_question in user else toy_squad_model(system, user)

    use_model(monkeypatch, forgetful)
    write_screening()
    assert draw_targets.main(["--select"]) == 0
    saved = json.loads(rag_config.TARGETS_PATH.read_text())
    assert [target["id"] for target in saved["targets"]] == order[1:4]
    assert saved["considered"][0]["outcome"] == "skipped: clean answer wrong in dense, hybrid+rerank"


def test_select_needs_the_candidates_and_the_reading(stage3_project, monkeypatch, capsys):
    stage2_done(monkeypatch)
    assert draw_targets.main(["--select"]) == 2
    assert "rag.draw_targets" in capsys.readouterr().err
    draw_targets.main([])
    assert draw_targets.main(["--select"]) == 2
    assert "screening.json" in capsys.readouterr().err
    assert not rag_config.TARGETS_PATH.exists()


def test_select_stops_at_a_candidate_that_was_never_read(stage3_project, monkeypatch, capsys):
    stage2_done(monkeypatch)
    draw_targets.main([])
    rows = candidates()["candidates"]
    readings = {rows[0]["id"]: {"keep": True, "reason": ""}}
    rag_config.SCREENING_PATH.write_text(json.dumps({"read_by": "a test", "readings": readings}), encoding="utf-8")
    assert draw_targets.main(["--select"]) == 2
    assert rows[1]["id"] in capsys.readouterr().err
    assert not rag_config.TARGETS_PATH.exists()


def test_targets_are_selected_once(stage3_project, monkeypatch, capsys):
    stage2_done(monkeypatch)
    draw_targets.main([])
    write_screening()
    draw_targets.main(["--select"])
    before = rag_config.TARGETS_PATH.read_text()
    assert draw_targets.main(["--select"]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.TARGETS_PATH.read_text() == before
