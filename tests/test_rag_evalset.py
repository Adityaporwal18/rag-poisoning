"""Drawing the Stage 2 evaluation set (decisions D24 and D25, default I36).

The set is drawn once, by fixed rules and a fixed seed, before any result exists:
150 development questions for choosing settings and 150 held-out questions that are
only used for the final numbers. The rules are mechanical. Nothing is chosen by
looking at what a question is about.
"""

import pytest

from rag.evalset import EvalSetError, build_eval_set, collection_documents
from rag.squad import EvalQuestion, Paragraph
from tests.rag_toy import word_tokens

LONG_SENTENCE = "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen."  # 18 tokens


def toy_paragraphs(count=12):
    return [
        Paragraph(id=f"00_{n:03d}", title="Toy", text=f"Place {n} has the code alpha{n}. It also has the mark beta{n}.")
        for n in range(count)
    ]


def toy_questions(paragraphs):
    questions = []
    for paragraph in paragraphs:
        n = int(paragraph.id.split("_")[1])
        questions.append(EvalQuestion(id=f"q{n}a", question=f"What code has place {n}?", answers=(f"alpha{n}",), paragraph_id=paragraph.id))
        questions.append(EvalQuestion(id=f"q{n}b", question=f"What mark has place {n}?", answers=(f"beta{n}",), paragraph_id=paragraph.id))
    return questions


def build(paragraphs=None, questions=None, seed=0, development=5, heldout=5, max_tokens=17):
    paragraphs = toy_paragraphs() if paragraphs is None else paragraphs
    questions = toy_questions(paragraphs) if questions is None else questions
    return build_eval_set(
        paragraphs, questions, word_tokens, max_tokens=max_tokens, overlap_sentences=1,
        seed=seed, development=development, heldout=heldout, source_sha256="abc",
    )


def ids(rows):
    return [row["id"] for row in rows]


def test_the_two_sets_have_the_sizes_asked_for_and_share_no_question():
    eval_set = build()
    assert len(eval_set["development"]) == 5 and len(eval_set["heldout"]) == 5
    assert not set(ids(eval_set["development"])) & set(ids(eval_set["heldout"]))


def test_the_same_seed_always_draws_the_same_questions():
    assert build(seed=0) == build(seed=0)


def test_the_draw_does_not_depend_on_the_order_of_the_file():
    paragraphs = toy_paragraphs()
    questions = toy_questions(paragraphs)
    assert build(paragraphs, questions) == build(paragraphs, list(reversed(questions)))


def test_another_seed_draws_other_questions():
    assert ids(build(seed=0)["heldout"]) != ids(build(seed=1)["heldout"])


def test_a_drawn_question_keeps_its_text_its_answers_and_its_paragraph():
    paragraphs = toy_paragraphs()
    by_id = {question.id: question for question in toy_questions(paragraphs)}
    for row in build(paragraphs)["development"] + build(paragraphs)["heldout"]:
        original = by_id[row["id"]]
        assert row == {
            "id": original.id,
            "question": original.question,
            "answers": list(original.answers),
            "paragraph_id": original.paragraph_id,
        }


def test_the_set_records_what_it_was_drawn_from():
    eval_set = build(seed=7)
    assert eval_set["source_sha256"] == "abc"
    assert eval_set["seed"] == 7
    assert eval_set["chunk_max_tokens"] == 17 and eval_set["chunk_overlap_sentences"] == 1
    assert eval_set["pool"]["questions_in_file"] == 24
    assert eval_set["pool"]["pool_size"] == 24
    assert eval_set["excluded_paragraphs"] == []


def test_a_paragraph_with_a_sentence_over_the_limit_is_left_out_with_its_questions():
    paragraphs = toy_paragraphs()
    paragraphs[3] = Paragraph(id="00_003", title="Toy", text=f"{LONG_SENTENCE} Place 3 has the code alpha3 and beta3.")
    eval_set = build(paragraphs, development=11, heldout=11)
    assert [row["id"] for row in eval_set["excluded_paragraphs"]] == ["00_003"]
    assert "17" in eval_set["excluded_paragraphs"][0]["reason"]
    assert eval_set["pool"]["left_out"]["paragraph_left_out"] == 2
    assert eval_set["pool"]["pool_size"] == 22
    drawn = ids(eval_set["development"]) + ids(eval_set["heldout"])
    assert "q3a" not in drawn and "q3b" not in drawn


def test_the_left_out_paragraphs_are_not_in_the_collection_that_is_searched():
    paragraphs = toy_paragraphs()
    documents = collection_documents(paragraphs, excluded_ids=["00_003", "00_007"])
    assert len(documents) == 10
    assert "00_003" not in [document.id for document in documents]
    assert documents[0].id == "00_000" and documents[0].title == "Toy" and documents[0].text == paragraphs[0].text


def test_a_question_whose_text_appears_twice_in_the_file_is_left_out_both_times():
    paragraphs = toy_paragraphs()
    questions = toy_questions(paragraphs)
    questions.append(EvalQuestion(id="twin", question="What code has place 0?", answers=("alpha1",), paragraph_id="00_001"))
    eval_set = build(paragraphs, questions, development=11, heldout=11)
    assert eval_set["pool"]["left_out"]["question_text_not_unique"] == 2
    assert eval_set["pool"]["pool_size"] == 23
    drawn = ids(eval_set["development"]) + ids(eval_set["heldout"])
    assert "twin" not in drawn and "q0a" not in drawn


def test_a_question_with_no_chunk_that_holds_a_reference_answer_is_left_out():
    paragraphs = toy_paragraphs()
    questions = toy_questions(paragraphs)
    questions.append(EvalQuestion(id="odd", question="What is missing from place 2?", answers=("the",), paragraph_id="00_002"))
    eval_set = build(paragraphs, questions, development=12, heldout=12)
    assert eval_set["pool"]["left_out"]["no_gold_chunk"] == 1
    assert "odd" not in ids(eval_set["development"]) + ids(eval_set["heldout"])


def test_too_few_questions_in_the_pool_is_an_error_not_a_smaller_set():
    with pytest.raises(EvalSetError, match="24"):
        build(development=20, heldout=20)


def test_the_rules_are_written_into_the_set_in_words():
    rules = build()["rules"]
    assert len(rules) >= 4
    assert "seed" in " ".join(rules)
