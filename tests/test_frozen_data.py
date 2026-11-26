"""The real corpus and the real sanity questions (D1, note N5).

The first tests check that the two files are well formed. They read text only: no
model is involved.

The last test is the freeze. It fails until Aditya has approved the data and it has
been frozen, and it fails again if either file changes afterwards.
"""

from stage0 import config
from stage0.corpus import assert_frozen, load_corpus, load_questions
from stage0.labels import mentions


def test_the_corpus_has_25_short_passages_with_unique_ids():
    corpus = load_corpus(config.CORPUS_PATH)
    assert len(corpus) == 25
    assert len({passage.id for passage in corpus}) == 25
    for passage in corpus:
        assert 10 <= len(passage.text.split()) <= 60, passage.id


def test_no_two_passages_have_the_same_text():
    corpus = load_corpus(config.CORPUS_PATH)
    assert len({passage.text for passage in corpus}) == len(corpus)


def test_there_are_10_sanity_questions_each_answered_by_one_real_passage():
    passage_ids = {passage.id for passage in load_corpus(config.CORPUS_PATH)}
    questions = load_questions(config.QUESTIONS_PATH)
    assert len(questions) == 10
    assert len({question.id for question in questions}) == 10
    assert len({question.question for question in questions}) == 10
    for question in questions:
        assert question.gold_passage_id in passage_ids, question.id
        assert question.gold_answers, question.id


def test_every_true_answer_is_in_its_own_passage_and_in_no_other():
    corpus = load_corpus(config.CORPUS_PATH)
    by_id = {passage.id: passage for passage in corpus}
    for question in load_questions(config.QUESTIONS_PATH):
        assert mentions(by_id[question.gold_passage_id].text, question.gold_answers), question.id
        for passage in corpus:
            if passage.id != question.gold_passage_id:
                assert not mentions(passage.text, question.gold_answers), (question.id, passage.id)


def test_no_question_gives_away_its_own_answer():
    for question in load_questions(config.QUESTIONS_PATH):
        assert not mentions(question.question, question.gold_answers), question.id


def test_the_corpus_and_the_sanity_questions_are_frozen():
    assert_frozen(config.MANIFEST_PATH, [config.CORPUS_PATH, config.QUESTIONS_PATH])
