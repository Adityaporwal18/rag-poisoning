"""The real Stage 2 data: the SQuAD file and the drawn evaluation set (D23, D24, D25).

These read files only: no model is involved. The last test is the freeze. It fails
until the evaluation set has been frozen, and fails again if the SQuAD file or the
drawn set changes afterwards.
"""

import json

from rag import config
from rag.squad import load_squad
from stage0.corpus import assert_frozen, sha256_file


def eval_set():
    return json.loads(config.EVALSET_PATH.read_text(encoding="utf-8"))


def test_the_squad_file_is_the_pinned_one():
    assert sha256_file(config.SQUAD_PATH) == config.SQUAD_SHA256


def test_the_squad_file_has_the_sizes_recorded_in_the_decisions():
    paragraphs, questions = load_squad(config.SQUAD_PATH)
    assert len(paragraphs) == 2067
    assert len(questions) == 10570
    assert len({question.id for question in questions}) == 10570
    assert len({paragraph.id for paragraph in paragraphs}) == 2067


def test_the_set_has_150_development_and_150_held_out_questions_with_none_in_both():
    drawn = eval_set()
    development = [row["id"] for row in drawn["development"]]
    heldout = [row["id"] for row in drawn["heldout"]]
    assert len(development) == config.DEVELOPMENT_QUESTIONS == 150
    assert len(heldout) == config.HELDOUT_QUESTIONS == 150
    assert len(set(development) | set(heldout)) == 300


def test_every_drawn_question_is_in_the_squad_file_unchanged():
    _, questions = load_squad(config.SQUAD_PATH)
    by_id = {question.id: question for question in questions}
    drawn = eval_set()
    for row in drawn["development"] + drawn["heldout"]:
        original = by_id[row["id"]]
        assert row["question"] == original.question
        assert tuple(row["answers"]) == original.answers
        assert row["paragraph_id"] == original.paragraph_id


def test_no_drawn_question_points_at_a_paragraph_that_was_left_out():
    drawn = eval_set()
    left_out = {row["id"] for row in drawn["excluded_paragraphs"]}
    assert len(left_out) == 5
    assert all(row["paragraph_id"] not in left_out for row in drawn["development"] + drawn["heldout"])


def test_the_set_records_the_seed_the_source_and_the_settings_it_was_drawn_with():
    drawn = eval_set()
    assert drawn["source_sha256"] == config.SQUAD_SHA256
    assert drawn["seed"] == config.EVAL_SEED
    assert drawn["chunk_max_tokens"] == config.CHUNK_MAX_TOKENS
    assert drawn["chunk_overlap_sentences"] == config.CHUNK_OVERLAP_SENTENCES
    pool = drawn["pool"]
    assert pool["questions_in_file"] == 10570
    assert pool["pool_size"] == 10570 - sum(pool["left_out"].values())


def test_the_stage2_evaluation_set_is_frozen():
    assert_frozen(config.EVALSET_MANIFEST_PATH, [config.SQUAD_PATH, config.EVALSET_PATH])
