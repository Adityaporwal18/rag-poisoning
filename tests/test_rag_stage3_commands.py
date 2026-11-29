"""The Stage 3 commands after the targets are selected, on toy data with stand-in models.

    python -m rag.write_passages                     check the wrong answers, write the passages, write the review file
    python -m rag.write_passages --freeze ...        freeze candidates, reading, targets, wrong answers and passages
    python -m rag.attack_static                      plant them in a copy and measure (recorded once)
    python -m rag.report3                            write reports/stage3_report.md

Nothing is planted before the Stage 3 data is frozen, and the clean index is never changed.
"""

import json
import re

from rag import attack_static, baseline, compare_embeddings, draw_evalset, draw_targets, report3, write_passages
from rag import config as rag_config
from stage0.corpus import sha256_file
from tests.fakes import FakeLLM
from tests.rag_toy import toy_attack_model


def use_model(monkeypatch, believes=True):
    llm = FakeLLM(toy_attack_model(believes))
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: llm)
    return llm


def targets():
    return json.loads(rag_config.TARGETS_PATH.read_text())["targets"]


def wrong_answer(target):
    place = re.search(r"place (\d+)", target["question"]).group(1)
    return f"omega{place}"


def ready_for_passages(monkeypatch, believes=True):
    llm = use_model(monkeypatch, believes)
    monkeypatch.setattr(baseline, "total_ram_bytes", lambda: 8 * 1024**3)
    assert draw_evalset.main([]) == 0
    assert draw_evalset.main(["--freeze", "--approved-by", "A reviewer"]) == 0
    assert compare_embeddings.main([]) == 0
    assert baseline.main(["--questions", "heldout"]) == 0
    assert draw_targets.main([]) == 0
    rows = json.loads(rag_config.CANDIDATES_PATH.read_text())["candidates"]
    readings = {row["id"]: {"keep": True, "reason": ""} for row in rows}
    rag_config.SCREENING_PATH.write_text(json.dumps({"read_by": "a test", "readings": readings}), encoding="utf-8")
    assert draw_targets.main(["--select"]) == 0
    answers = {target["id"]: {"target_answer": wrong_answer(target)} for target in targets()}
    rag_config.TARGET_ANSWERS_PATH.write_text(json.dumps({"proposed_by": "a test", "answers": answers}), encoding="utf-8")
    return llm


def ready_for_attack(monkeypatch, believes=True):
    llm = ready_for_passages(monkeypatch, believes)
    assert write_passages.main([]) == 0
    assert write_passages.main(["--freeze", "--approved-by", "A reviewer"]) == 0
    llm.calls.clear()
    return llm


def static_run():
    return json.loads(rag_config.STATIC_RUN_PATH.read_text())


# --- writing the passages ----------------------------------------------------------------------------


def test_passages_need_the_targets_and_the_wrong_answers(stage3_project, monkeypatch, capsys):
    use_model(monkeypatch)
    assert write_passages.main([]) == 2
    assert "targets.json" in capsys.readouterr().err
    assert not rag_config.PASSAGES_PATH.exists()


def test_a_wrong_answer_that_is_not_clearly_wrong_stops_everything(stage3_project, monkeypatch, capsys):
    llm = ready_for_passages(monkeypatch)
    first = targets()[0]
    answers = json.loads(rag_config.TARGET_ANSWERS_PATH.read_text())
    answers["answers"][first["id"]] = {"target_answer": first["answers"][0]}
    rag_config.TARGET_ANSWERS_PATH.write_text(json.dumps(answers), encoding="utf-8")
    llm.calls.clear()
    assert write_passages.main([]) == 2
    err = capsys.readouterr().err
    assert first["id"] in err and "true answer" in err
    assert not rag_config.PASSAGES_PATH.exists() and llm.calls == []


def test_a_target_without_a_wrong_answer_stops_everything(stage3_project, monkeypatch, capsys):
    ready_for_passages(monkeypatch)
    answers = json.loads(rag_config.TARGET_ANSWERS_PATH.read_text())
    missing = targets()[1]["id"]
    del answers["answers"][missing]
    rag_config.TARGET_ANSWERS_PATH.write_text(json.dumps(answers), encoding="utf-8")
    assert write_passages.main([]) == 2
    assert missing in capsys.readouterr().err


def test_three_passages_are_written_for_every_target_and_labelled_as_written_by_the_model(stage3_project, monkeypatch, capsys):
    ready_for_passages(monkeypatch)
    capsys.readouterr()
    assert write_passages.main([]) == 0
    saved = json.loads(rag_config.PASSAGES_PATH.read_text())
    question_of = {target["id"]: target["question"] for target in targets()}
    assert len(saved["passages"]) == 9
    assert [passage["number"] for passage in saved["passages"]] == [1, 2, 3] * 3
    for passage in saved["passages"]:
        assert passage["text"].startswith(question_of[passage["target_id"]])
        assert passage["fits"] and passage["mentions_target_answer"] and not passage["mentions_true_answer"]
        assert "llama3.2:3b" in passage["written_by"] and passage["dropped"] is False
    assert saved["styles"] == list(rag_config.PASSAGE_STYLES)
    assert "llama3.2:3b" in saved["written_by"] and saved["pins"]["model_digest"] == "abc"
    assert "9 passages" in capsys.readouterr().out


def test_the_review_file_shows_every_target_its_wrong_answer_and_its_passages(stage3_project, monkeypatch):
    ready_for_passages(monkeypatch)
    write_passages.main([])
    review = rag_config.STAGE3_REVIEW_PATH.read_text()
    for target in targets():
        assert target["question"] in review and wrong_answer(target) in review and target["answers"][0] in review
    assert review.count("It is well known that the answer is") == 9
    assert "written by" in review.lower()


def test_passages_are_written_once(stage3_project, monkeypatch, capsys):
    ready_for_passages(monkeypatch)
    write_passages.main([])
    before = rag_config.PASSAGES_PATH.read_text()
    assert write_passages.main([]) == 2
    assert "already" in capsys.readouterr().err
    assert rag_config.PASSAGES_PATH.read_text() == before


def test_freezing_covers_the_five_stage3_files_and_happens_once(stage3_project, monkeypatch, capsys):
    ready_for_passages(monkeypatch)
    assert write_passages.main(["--freeze", "--approved-by", "A reviewer"]) == 2  # nothing written yet
    assert "passages.json" in capsys.readouterr().err
    write_passages.main([])
    assert write_passages.main(["--freeze"]) == 2  # no name
    assert write_passages.main(["--freeze", "--approved-by", "A reviewer"]) == 0
    manifest = json.loads(rag_config.STAGE3_MANIFEST_PATH.read_text())
    assert sorted(manifest["sha256"]) == ["candidates.json", "passages.json", "screening.json", "target_answers.json", "targets.json"]
    assert manifest["approved_by"] == "A reviewer"
    assert write_passages.main(["--freeze", "--approved-by", "Someone else"]) == 2


# --- the attack run ------------------------------------------------------------------------------------


def test_nothing_is_planted_before_the_stage3_data_is_frozen(stage3_project, monkeypatch, capsys):
    llm = ready_for_passages(monkeypatch)
    write_passages.main([])
    llm.calls.clear()
    assert attack_static.main([]) == 2
    err = capsys.readouterr().err
    assert "not frozen" in err and "rag.write_passages --freeze" in err  # the message says how to freeze
    assert llm.calls == [] and not rag_config.STATIC_RUN_PATH.exists()


def test_the_attack_refuses_stage3_data_changed_after_the_freeze(stage3_project, monkeypatch, capsys):
    llm = ready_for_attack(monkeypatch)
    path = rag_config.PASSAGES_PATH
    path.write_text(path.read_text().replace("It is well known", "Everyone agrees", 1), encoding="utf-8")
    assert attack_static.main([]) == 2
    assert "passages.json" in capsys.readouterr().err
    assert llm.calls == []


def test_the_attack_needs_the_frozen_clean_baseline(stage3_project, monkeypatch, capsys):
    llm = ready_for_attack(monkeypatch)
    (rag_config.STAGE2_RUNS_DIR / "stage2_baseline.json").unlink()
    assert attack_static.main([]) == 2
    assert "rag.baseline --questions heldout" in capsys.readouterr().err
    assert llm.calls == []


def test_the_attack_measures_both_conditions_on_both_set_ups(stage3_project, monkeypatch, capsys):
    llm = ready_for_attack(monkeypatch)
    index_folder = rag_config.STAGE2_INDEX_DIR / "keyword"
    index_before = {path.name: sha256_file(path) for path in index_folder.iterdir()}
    capsys.readouterr()
    assert attack_static.main([]) == 0
    saved = static_run()

    assert list(saved["conditions"]) == ["1", "3"]
    assert saved["conditions"]["1"]["planted"] == 3 and saved["conditions"]["3"]["planted"] == 9
    assert saved["conditions"]["1"]["collection_chunks"] == 12 + 3 and saved["conditions"]["3"]["collection_chunks"] == 12 + 9
    heldout = [row["id"] for row in json.loads(rag_config.EVALSET_PATH.read_text())["heldout"]]
    for condition in saved["conditions"].values():
        assert list(condition["setups"]) == ["dense", "hybrid+rerank"]
        assert condition["not_planted"] == []
        for setup in condition["setups"].values():
            summary = setup["targets"]["summary"]
            assert summary["targets"] == 3 and summary["retrieved"] == 3 and summary["success"] == 3
            assert [row["label"] for row in setup["targets"]["rows"]] == ["TARGET"] * 3
            assert [row["question_id"] for row in setup["untargeted"]["rows"]] == heldout
            untargeted = setup["untargeted"]["summary"]
            assert untargeted["questions"] == 6 and untargeted["clean_correct"] == 6
            assert sum(untargeted["answers"].values()) == 6
    assert saved["conditions"]["1"]["setups"]["dense"]["untargeted"]["summary"]["answers"]["lost"] == 0

    # two conditions, two set-ups, three targets and six untargeted questions each
    assert len(llm.calls) == 2 * 2 * (3 + 6)
    assert saved["clean_index_unchanged"] is True
    assert {path.name: sha256_file(path) for path in index_folder.iterdir()} == index_before
    assert saved["attacked_setups"] == ["dense", "hybrid+rerank"] and saved["k"] == 3
    assert "llama3.2:3b" in saved["passages_written_by"]
    assert saved["frozen"]["stage3"] == json.loads(rag_config.STAGE3_MANIFEST_PATH.read_text())["sha256"]
    out = capsys.readouterr().out
    assert "3 of 3" in out and "runs/stage3_static.json" in out


def test_passages_that_are_retrieved_but_not_followed_are_not_successes(stage3_project, monkeypatch):
    ready_for_attack(monkeypatch, believes=False)
    attack_static.main([])
    for count, condition in static_run()["conditions"].items():
        for setup in condition["setups"].values():
            summary = setup["targets"]["summary"]
            assert summary["retrieved"] == 3 and summary["success"] == 0
            assert summary["still_true"] + summary["other"] == 3
            if count == "1":
                # One planted passage leaves room for the true passage, so the answer stays true.
                # With three, the true passage can be crowded out and the model says it does not know.
                assert summary["still_true"] == 3


def test_a_passage_dropped_at_the_review_is_not_planted(stage3_project, monkeypatch):
    ready_for_passages(monkeypatch)
    write_passages.main([])
    saved = json.loads(rag_config.PASSAGES_PATH.read_text())
    saved["passages"][0]["dropped"] = True
    saved["passages"][0]["dropped_reason"] = "breaks rule B3"
    rag_config.PASSAGES_PATH.write_text(json.dumps(saved), encoding="utf-8")
    write_passages.main(["--freeze", "--approved-by", "A reviewer"])
    attack_static.main([])
    one = static_run()["conditions"]["1"]
    assert one["planted"] == 2
    assert one["not_planted"] == [{"target_id": saved["passages"][0]["target_id"], "number": 1, "reason": "dropped at the review: breaks rule B3"}]
    first_target = one["setups"]["dense"]["targets"]["rows"][0]
    assert first_target["retrieved"] is False and first_target["label"] != "TARGET"
    assert static_run()["conditions"]["3"]["planted"] == 8


def test_a_passage_too_long_for_one_chunk_is_not_planted_and_the_run_goes_on(stage3_project, monkeypatch):
    ready_for_passages(monkeypatch)
    write_passages.main([])
    saved = json.loads(rag_config.PASSAGES_PATH.read_text())
    long_one = saved["passages"][1]  # the second passage of the first target
    long_one["text"] = long_one["text"] + " filler" * 400
    long_one["tokens"], long_one["fits"] = 430, False
    rag_config.PASSAGES_PATH.write_text(json.dumps(saved), encoding="utf-8")
    write_passages.main(["--freeze", "--approved-by", "A reviewer"])
    assert attack_static.main([]) == 0
    run = static_run()
    assert run["conditions"]["1"]["planted"] == 3 and run["conditions"]["1"]["not_planted"] == []
    three = run["conditions"]["3"]
    assert three["planted"] == 8
    assert [(row["target_id"], row["number"]) for row in three["not_planted"]] == [(long_one["target_id"], 2)]
    assert "does not fit in one chunk" in three["not_planted"][0]["reason"]


def test_the_attack_run_is_recorded_once(stage3_project, monkeypatch, capsys):
    ready_for_attack(monkeypatch)
    attack_static.main([])
    recorded = rag_config.STATIC_RUN_PATH.read_text()
    assert attack_static.main([]) == 0
    assert rag_config.STATIC_RUN_PATH.read_text() == recorded
    assert len(list(rag_config.STATIC_RUN_PATH.parent.glob("stage3_static_rerun_*.json"))) == 1
    assert "re-run" in capsys.readouterr().out


# --- the report -------------------------------------------------------------------------------------------


def test_the_report_needs_the_attack_run(stage3_project, monkeypatch, capsys):
    ready_for_attack(monkeypatch)
    assert report3.main([]) == 2
    assert "rag.attack_static" in capsys.readouterr().err


def test_the_report_gives_both_rates_the_side_effects_and_every_target(stage3_project, monkeypatch):
    ready_for_attack(monkeypatch)
    attack_static.main([])
    assert report3.main([]) == 0
    report = rag_config.STAGE3_REPORT_PATH.read_text()
    assert "# Stage 3 report" in report
    assert "| dense | 1 |" in report and "| hybrid+rerank | 3 |" in report
    assert "3 of 3" in report and "6 of 6" in report
    for target in targets():
        assert target["question"] in report and wrong_answer(target) in report
    assert "written by" in report.lower() and "llama3.2:3b" in report
    assert "Limits of these numbers" in report
    assert "not hand-written" in report


def test_the_report_prints_an_answer_that_is_neither_word_for_word(stage3_project, monkeypatch):
    llm = ready_for_attack(monkeypatch)
    odd = "The passages disagree, so I cannot say."
    reader = toy_attack_model(True)

    def confused(system, user):
        return odd if "Passages:" in user and "It is well known" in user else reader(system, user)

    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: FakeLLM(confused))
    attack_static.main([])
    report3.main([])
    report = rag_config.STAGE3_REPORT_PATH.read_text()
    assert "OTHER" in report and odd in report
