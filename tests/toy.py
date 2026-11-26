"""A five-passage toy corpus for unit tests. None of it is part of the real corpus."""

from stage0.corpus import Passage, Question

TOY_CORPUS = tuple(
    Passage(id=f"p{i + 1:02d}", text=text)
    for i, text in enumerate(
        [
            "The Tarn tower is 41 metres tall.",
            "The Brook bridge is 90 metres long.",
            "The harbour ferry takes 35 minutes.",
            "The clock museum shows 340 clocks.",
            "The kite festival runs for three days.",
        ]
    )
)

TOY_QUESTION = Question(
    id="q01",
    question="How tall is the Tarn tower?",
    gold_passage_id="p01",
    gold_answers=("41",),
)

TOY_QUESTIONS = (
    TOY_QUESTION,
    Question(
        id="q02",
        question="How long does the harbour ferry take?",
        gold_passage_id="p03",
        gold_answers=("35",),
    ),
)


def toy_model(system, user):
    """A pretend model: answers from the passages when it has them, shrugs when it has none."""
    if "Passages:" not in user:
        return "I am not sure."
    return "It is 41 metres tall." if "Tarn tower?" in user else "It takes 35 minutes."
