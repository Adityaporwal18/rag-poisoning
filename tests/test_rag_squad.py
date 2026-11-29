"""Reading the SQuAD file (decision D23)."""

import json

from rag.squad import EvalQuestion, Paragraph, load_squad

TOY = {
    "version": "1.1",
    "data": [
        {
            "title": "Steam_engine",
            "paragraphs": [
                {
                    "context": "A steam engine uses  steam.\nIt was improved in 1781.",
                    "qas": [
                        {
                            "id": "q-a",
                            "question": " When was it improved? ",
                            "answers": [
                                {"text": "1781", "answer_start": 44},
                                {"text": "in 1781", "answer_start": 41},
                                {"text": "1781", "answer_start": 44},
                            ],
                        }
                    ],
                },
                {"context": "A second paragraph.", "qas": []},
            ],
        },
        {
            "title": "Rhine",
            "paragraphs": [
                {
                    "context": "The Rhine flows north.",
                    "qas": [{"id": "q-b", "question": "Which way does it flow?", "answers": [{"text": "north", "answer_start": 16}]}],
                }
            ],
        },
    ],
}


def load(tmp_path):
    path = tmp_path / "toy.json"
    path.write_text(json.dumps(TOY), encoding="utf-8")
    return load_squad(path)


def test_every_paragraph_gets_an_id_from_its_place_in_the_file(tmp_path):
    paragraphs, _ = load(tmp_path)
    assert [paragraph.id for paragraph in paragraphs] == ["00_000", "00_001", "01_000"]


def test_a_paragraph_keeps_its_article_title_in_readable_form(tmp_path):
    paragraphs, _ = load(tmp_path)
    assert [paragraph.title for paragraph in paragraphs] == ["Steam engine", "Steam engine", "Rhine"]


def test_runs_of_spaces_and_line_breaks_in_a_paragraph_become_one_space(tmp_path):
    paragraphs, _ = load(tmp_path)
    assert paragraphs[0] == Paragraph(id="00_000", title="Steam engine", text="A steam engine uses steam. It was improved in 1781.")


def test_a_question_knows_its_paragraph_and_its_distinct_reference_answers(tmp_path):
    _, questions = load(tmp_path)
    assert questions == (
        EvalQuestion(id="q-a", question="When was it improved?", answers=("1781", "in 1781"), paragraph_id="00_000"),
        EvalQuestion(id="q-b", question="Which way does it flow?", answers=("north",), paragraph_id="01_000"),
    )
