"""Loading the data files, and the freeze mechanism behind note N5.

These tests use throwaway files. tests/test_frozen_data.py checks the real ones.
"""

import json

import pytest

from stage0.corpus import (
    DataNotFrozenError,
    FrozenDataChangedError,
    Passage,
    Question,
    assert_frozen,
    freeze,
    load_corpus,
    load_frozen_data,
    load_questions,
    sha256_file,
)

PASSAGES = [
    {"id": "p01", "topic": "towers", "text": "The Tarn tower is 41 metres tall."},
    {"id": "p02", "topic": "bridges", "text": "The Brook bridge is 90 metres long."},
]
QUESTIONS = [
    {
        "id": "q01",
        "question": "How tall is the Tarn tower?",
        "gold_passage_id": "p01",
        "gold_answers": ["41"],
    }
]


@pytest.fixture
def files(tmp_path):
    corpus = tmp_path / "corpus.json"
    questions = tmp_path / "sanity_questions.json"
    corpus.write_text(json.dumps(PASSAGES, indent=2), encoding="utf-8")
    questions.write_text(json.dumps(QUESTIONS, indent=2), encoding="utf-8")
    return corpus, questions, tmp_path / "frozen_manifest.json"


def test_the_corpus_loads_as_passages(files):
    corpus, _, _ = files
    assert load_corpus(corpus) == (
        Passage(id="p01", text="The Tarn tower is 41 metres tall.", topic="towers"),
        Passage(id="p02", text="The Brook bridge is 90 metres long.", topic="bridges"),
    )


def test_the_questions_load_with_their_true_answers(files):
    _, questions, _ = files
    assert load_questions(questions) == (
        Question(
            id="q01",
            question="How tall is the Tarn tower?",
            gold_passage_id="p01",
            gold_answers=("41",),
        ),
    )


def test_a_loaded_passage_cannot_be_edited_in_place(files):
    corpus, _, _ = files
    with pytest.raises(AttributeError):
        load_corpus(corpus)[0].text = "something else"


def test_the_fingerprint_changes_when_one_character_changes(files):
    corpus, _, _ = files
    before = sha256_file(corpus)
    corpus.write_text(corpus.read_text(encoding="utf-8").replace("41", "42"), encoding="utf-8")
    assert len(before) == 64
    assert sha256_file(corpus) != before


def test_data_that_was_never_frozen_is_reported_as_not_frozen(files):
    corpus, questions, manifest = files
    with pytest.raises(DataNotFrozenError):
        assert_frozen(manifest, [corpus, questions])


def test_frozen_data_passes_the_check(files):
    corpus, questions, manifest = files
    written = freeze(manifest, [corpus, questions], approved_by="Aditya")

    checked = assert_frozen(manifest, [corpus, questions])
    assert checked == written
    assert checked["approved_by"] == "Aditya"
    assert checked["sha256"] == {
        "corpus.json": sha256_file(corpus),
        "sanity_questions.json": sha256_file(questions),
    }
    assert checked["frozen_on"]


def test_changing_the_corpus_after_the_freeze_is_detected(files):
    corpus, questions, manifest = files
    freeze(manifest, [corpus, questions], approved_by="Aditya")
    corpus.write_text(corpus.read_text(encoding="utf-8").replace("41", "42"), encoding="utf-8")
    with pytest.raises(FrozenDataChangedError, match="corpus.json"):
        assert_frozen(manifest, [corpus, questions])


def test_changing_the_questions_after_the_freeze_is_detected(files):
    corpus, questions, manifest = files
    freeze(manifest, [corpus, questions], approved_by="Aditya")
    questions.write_text(questions.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(FrozenDataChangedError, match="sanity_questions.json"):
        assert_frozen(manifest, [corpus, questions])


def test_the_freeze_cannot_be_redone_silently(files):
    corpus, questions, manifest = files
    freeze(manifest, [corpus, questions], approved_by="Aditya")
    with pytest.raises(FileExistsError):
        freeze(manifest, [corpus, questions], approved_by="Aditya")


def test_nothing_loads_for_a_run_until_the_data_is_frozen(files):
    corpus, questions, manifest = files
    with pytest.raises(DataNotFrozenError):
        load_frozen_data(corpus, questions, manifest)

    freeze(manifest, [corpus, questions], approved_by="Aditya")
    passages, loaded_questions, checked = load_frozen_data(corpus, questions, manifest)
    assert len(passages) == 2 and len(loaded_questions) == 1
    assert checked["approved_by"] == "Aditya"
