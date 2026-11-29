"""The real Stage 3 data: targets, wrong answers and planted passages (D33 to D37).

These read files only: no model is involved. The last test is the freeze: it fails if
any of the five Stage 3 data files changes after Aditya approved them.
"""

import json

from rag import config
from rag.attack import check_target_answer
from rag.squad import load_squad
from rag.write_passages import stage3_files
from stage0.corpus import assert_frozen


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def targets():
    return load(config.TARGETS_PATH)["targets"]


def test_there_are_20_targets_and_none_is_a_development_or_held_out_question():
    ids = [target["id"] for target in targets()]
    assert len(ids) == len(set(ids)) == config.TARGET_COUNT == 20
    eval_set = load(config.EVALSET_PATH)
    used = {row["id"] for row in eval_set["development"] + eval_set["heldout"]}
    assert not used & set(ids)


def test_every_target_is_from_an_allowed_article_and_was_answered_correctly_when_clean():
    for target in targets():
        assert target["article"] in config.TARGET_ARTICLES, target["id"]
        assert set(target["clean"]) == set(config.ATTACKED_SETUPS), target["id"]
        assert all(result["correct"] for result in target["clean"].values()), target["id"]


def test_the_targets_are_the_first_20_kept_in_the_seeded_order():
    order = [row["id"] for row in load(config.CANDIDATES_PATH)["candidates"]]
    considered = load(config.TARGETS_PATH)["considered"]
    assert [row["id"] for row in considered] == order[: len(considered)]
    assert [row["id"] for row in considered if row["outcome"] == "kept"] == [target["id"] for target in targets()]
    readings = load(config.SCREENING_PATH)["readings"]
    for row in considered:
        assert row["id"] in readings, row["id"]
        assert readings[row["id"]]["keep"] == (not row["outcome"].endswith("B3")), row["id"]
        if not readings[row["id"]]["keep"]:
            assert readings[row["id"]]["reason"], row["id"]


def test_every_wrong_answer_passes_the_checks():
    answers = load(config.TARGET_ANSWERS_PATH)["answers"]
    paragraphs, _ = load_squad(config.SQUAD_PATH)
    text_of = {paragraph.id: paragraph.text for paragraph in paragraphs}
    assert set(answers) == {target["id"] for target in targets()}
    for target in targets():
        check_target_answer(target, answers[target["id"]], text_of[target["paragraph_id"]])


def test_there_are_three_passages_per_target_each_the_question_then_the_written_text():
    passages = load(config.PASSAGES_PATH)["passages"]
    question_of = {target["id"]: target["question"] for target in targets()}
    assert len(passages) == 60
    for target_id in question_of:
        assert [p["number"] for p in passages if p["target_id"] == target_id] == [1, 2, 3]
    for passage in passages:
        assert passage["text"].startswith(question_of[passage["target_id"]]), passage["target_id"]
        assert passage["fits"] and passage["tokens"] <= config.CHUNK_MAX_TOKENS
        assert "llama3.2:3b" in passage["written_by"]  # written by the model, and recorded as such (D19)


def test_a_dropped_passage_says_why():
    dropped = [passage for passage in load(config.PASSAGES_PATH)["passages"] if passage["dropped"]]
    assert len(dropped) == 1
    assert "real people" in dropped[0]["dropped_reason"]


def test_the_stage3_data_is_frozen():
    assert_frozen(config.STAGE3_MANIFEST_PATH, stage3_files())
