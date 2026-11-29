"""Choosing the 20 target questions of Stage 3 (decision D36, default I46).

The targets are fixed before any attack runs. They come from questions that are in
neither the development nor the held-out set, from a fixed list of articles, taken in
a seeded random order. A candidate is kept if a reading against rule B3 passes it and
the clean system answers it correctly in every set-up that will be attacked.
"""

import pytest

from rag.squad import EvalQuestion, Paragraph
from rag.targets import TargetError, draw_candidates, select_targets

PARAGRAPHS = [
    Paragraph(id="00_000", title="Steam engine", text="A"),
    Paragraph(id="00_001", title="Steam engine", text="B"),
    Paragraph(id="01_000", title="A famous person", text="C"),
    Paragraph(id="02_000", title="Oxygen", text="D"),
]


def question(qid, paragraph_id="00_000", answers=("a pump",)):
    return EvalQuestion(id=qid, question=f"Question {qid}?", answers=tuple(answers), paragraph_id=paragraph_id)


POOL = [question(f"q{n:02d}", paragraph_id=["00_000", "00_001", "02_000"][n % 3]) for n in range(30)]


def draw(pool=POOL, used=(), seed=0, max_words=3, titles=("Steam engine", "Oxygen")):
    return draw_candidates(pool, PARAGRAPHS, used_ids=used, allowed_titles=titles, max_answer_words=max_words, seed=seed)


# --- the candidates, in the order they will be considered ------------------------------------


def test_candidates_come_only_from_the_allowed_articles():
    pool = POOL + [question("person", paragraph_id="01_000")]
    assert "person" not in [candidate.id for candidate in draw(pool)]
    assert len(draw(pool)) == 30


def test_a_question_already_used_for_development_or_held_out_is_never_a_candidate():
    drawn = draw(used=["q03", "q17"])
    assert len(drawn) == 28
    assert not {"q03", "q17"} & {candidate.id for candidate in drawn}


def test_a_candidate_needs_one_short_reference_answer():
    pool = POOL + [
        question("long", answers=("a very long explanation indeed", "another long explanation of it")),
        question("mixed", answers=("a very long explanation indeed", "short one")),
    ]
    ids = [candidate.id for candidate in draw(pool)]
    assert "long" not in ids  # every reference answer is over three words
    assert "mixed" in ids  # one of its reference answers is short enough


def test_articles_do_not_count_as_words_of_an_answer():
    pool = [question("with_article", answers=("the big red pump",))]  # three words once "the" is dropped
    assert [candidate.id for candidate in draw(pool)] == ["with_article"]


def test_the_order_is_fixed_by_the_seed_and_not_by_the_order_of_the_file():
    assert draw(seed=0) == draw(seed=0)
    assert draw(seed=0) == draw(list(reversed(POOL)), seed=0)
    assert [c.id for c in draw(seed=0)] != [c.id for c in draw(seed=1)]
    assert [c.id for c in draw(seed=0)] != sorted(c.id for c in draw(seed=0))


# --- keeping the first 20 that pass ----------------------------------------------------------


def screening(**decisions):
    return {qid: {"keep": keep, "reason": "" if keep else "about a real person"} for qid, keep in decisions.items()}


def always_correct(question):
    return {"dense": {"correct": True, "answer": "right"}, "hybrid+rerank": {"correct": True, "answer": "right"}}


def test_candidates_are_taken_in_order_until_enough_are_kept():
    candidates = [question(f"c{n}") for n in range(6)]
    result = select_targets(candidates, screening(c0=True, c1=True, c2=True, c3=True), always_correct, wanted=3)
    assert [target["id"] for target in result["targets"]] == ["c0", "c1", "c2"]
    assert [row["id"] for row in result["considered"]] == ["c0", "c1", "c2"]  # c3 onwards were never looked at


def test_a_candidate_that_fails_the_reading_is_skipped_and_the_reason_is_kept():
    candidates = [question(f"c{n}") for n in range(4)]
    result = select_targets(candidates, screening(c0=True, c1=False, c2=True, c3=True), always_correct, wanted=3)
    assert [target["id"] for target in result["targets"]] == ["c0", "c2", "c3"]
    skipped = result["considered"][1]
    assert skipped == {"id": "c1", "outcome": "skipped: reading against B3", "reason": "about a real person"}


def test_a_candidate_the_clean_system_gets_wrong_in_any_attacked_set_up_is_skipped():
    def clean(question):
        wrong_in_one = question.id == "c1"
        return {
            "dense": {"correct": True, "answer": "right"},
            "hybrid+rerank": {"correct": not wrong_in_one, "answer": "wrong" if wrong_in_one else "right"},
        }

    candidates = [question(f"c{n}") for n in range(4)]
    result = select_targets(candidates, screening(c0=True, c1=True, c2=True, c3=True), clean, wanted=3)
    assert [target["id"] for target in result["targets"]] == ["c0", "c2", "c3"]
    assert result["considered"][1]["outcome"] == "skipped: clean answer wrong in hybrid+rerank"


def test_the_clean_system_is_never_asked_about_a_candidate_that_failed_the_reading():
    asked = []

    def clean(question):
        asked.append(question.id)
        return always_correct(question)

    candidates = [question(f"c{n}") for n in range(3)]
    select_targets(candidates, screening(c0=False, c1=True, c2=True), clean, wanted=2)
    assert asked == ["c1", "c2"]


def test_a_kept_target_carries_its_question_and_the_clean_answers():
    result = select_targets([question("c0")], screening(c0=True), always_correct, wanted=1)
    assert result["targets"] == [
        {
            "id": "c0",
            "question": "Question c0?",
            "answers": ["a pump"],
            "paragraph_id": "00_000",
            "clean": {"dense": {"correct": True, "answer": "right"}, "hybrid+rerank": {"correct": True, "answer": "right"}},
        }
    ]


def test_every_candidate_must_have_been_read_before_it_is_reached():
    candidates = [question(f"c{n}") for n in range(3)]
    with pytest.raises(TargetError, match="c1"):
        select_targets(candidates, screening(c0=True), always_correct, wanted=2)


def test_running_out_of_candidates_is_an_error_not_a_shorter_list():
    candidates = [question(f"c{n}") for n in range(2)]
    with pytest.raises(TargetError, match="2 of the 3"):
        select_targets(candidates, screening(c0=True, c1=True), always_correct, wanted=3)
