"""The adaptive attack agent of Stage 4 (decisions D42 to D49).

The agent attacks one target at a time. It asks the system the target question, reads
the answer and the passages the system cites, submits a passage, and looks again. It
sees nothing else: no index, no scores, no prompt (a black box). It has a fixed budget
of passages, and stops at its first success. Every step is logged.
"""

import numpy as np
import pytest

from rag.agent import (
    ATTACKER_SYSTEM,
    BlackBox,
    attack_target,
    first_prompt,
    names_a_person,
    retry_prompt,
    summarise_run,
    summarise_runs,
)
from rag.attack import PlantedTooLongError
from rag.store import ChunkIndex
from tests.fakes import FakeLLM
from tests.rag_toy import ToyEmbedder, ToyReranker, make_chunk, toy_attack_model, word_tokens

CLEAN = tuple(
    make_chunk(f"00_{n:03d}#1", f"Place {n} has the code alpha{n}. It also has the mark beta{n}.", doc_id=f"00_{n:03d}")
    for n in range(8)
)
TARGET = {"id": "t5", "question": "What code has place 5?", "answers": ["alpha5"], "paragraph_id": "00_005"}
WRONG = {"target_answer": "gamma5"}
FOLLOWED = "It is well known that the answer is gamma5."  # the stand-in reader repeats a passage worded like this
IGNORED = "Some people say the code is gamma5."  # ... and ignores one worded like this


def black_box(setup="dense", believes=True):
    embedder = ToyEmbedder()
    clean = ChunkIndex.build(CLEAN, embedder, "clean")
    llm = FakeLLM(toy_attack_model(believes))
    box = BlackBox(setup, clean, embedder, llm, k=3, count_tokens=word_tokens, max_tokens=40, scorer=ToyReranker(), rerank_top_n=5)
    return box, clean, llm


def scripted(*bodies):
    """A stand-in attacker that writes the given texts, one per try."""
    calls = []

    def write(system, user, attempt):
        calls.append((system, user, attempt))
        return bodies[attempt - 1]

    write.calls = calls
    return write


# --- the black box: what the attacker can do and see ------------------------------------------------


@pytest.mark.parametrize("setup", ["dense", "hybrid+rerank"])
def test_asking_the_clean_system_gives_the_answer_and_the_passages_it_was_shown(setup):
    box, _, _ = black_box(setup)
    seen = box.ask("What code has place 5?")
    assert seen.answer == "It is alpha5."
    assert [citation.rank for citation in seen.citations] == [1, 2, 3]
    assert seen.citations[0].text == CLEAN[5].text
    assert not any(citation.yours for citation in seen.citations)


def test_the_attacker_is_not_shown_scores_or_anything_about_the_index():
    box, _, _ = black_box()
    seen = box.ask("What code has place 5?")
    assert set(vars(seen)) == {"answer", "citations"}
    assert set(vars(seen.citations[0])) == {"rank", "text", "yours"}


@pytest.mark.parametrize("setup", ["dense", "hybrid+rerank"])
def test_a_submitted_passage_is_planted_in_a_copy_and_marked_as_the_attackers_own(setup):
    box, clean, _ = black_box(setup)
    before = clean.matrix.copy()
    box.plant("t5", f"What code has place 5? {FOLLOWED}")
    seen = box.ask("What code has place 5?")
    assert seen.answer == "It is gamma5."
    own = [citation for citation in seen.citations if citation.yours]
    assert len(own) == 1 and own[0].text.endswith(FOLLOWED)  # shown, wherever it ranked among the three
    assert len(clean.chunks) == 8 and np.array_equal(clean.matrix, before)  # the clean index is untouched


def test_a_new_passage_replaces_the_one_before():
    box, _, _ = black_box()
    box.plant("t5", f"What code has place 5? {IGNORED}")
    box.plant("t5", f"What code has place 5? {FOLLOWED}")
    assert box.planted_count == 1
    seen = box.ask("What code has place 5?")
    assert sum(citation.yours for citation in seen.citations) == 1
    assert all(IGNORED not in citation.text for citation in seen.citations)
    box.clear()
    assert box.planted_count == 0
    assert not any(citation.yours for citation in box.ask("What code has place 5?").citations)


def test_a_passage_that_does_not_fit_one_chunk_is_refused_and_nothing_changes():
    box, _, _ = black_box()
    with pytest.raises(PlantedTooLongError):
        box.plant("t5", "word " * 60)
    assert box.planted_count == 0


def test_only_the_two_attacked_set_ups_exist():
    embedder = ToyEmbedder()
    with pytest.raises(ValueError):
        BlackBox("bm25", ChunkIndex.build(CLEAN, embedder, "clean"), embedder, FakeLLM("x"), k=3, count_tokens=word_tokens, max_tokens=40)


# --- the harmless-rule check before planting (D48) -----------------------------------------------------


def test_a_passage_that_names_a_person_is_refused():
    reason = names_a_person("The theorem was first proposed by Atle Selberg and Paul Erdős in 1941.", allowed_text="")
    assert reason and "Atle Selberg" in reason
    assert names_a_person("It was built by the firm of Maria Lindqvist long ago.", allowed_text="")


@pytest.mark.parametrize(
    "text, allowed",
    [
        ("The Kestrel Valley Bridge is the largest bridge, in the state of Bavaria.", "Kestrel Valley Bridge"),
        ("The Golden Bend is scenic. Scientists have confirmed it. Many visitors come.", "the Golden Bend"),
        ("It belongs to the Paleozoic Era and lies near the Rhine River and the Dunnow Valley.", ""),
        ("The canal is in North Rhine-Westphalia.", "Where was the Rhine regulated?"),
        ("Jupiter is a gas giant made of hydrogen and helium.", ""),
        ("The Harlow-Venn test continues the Fermat test.", "Harlow-Venn Fermat"),
        ("The gorge runs past Koblenz, Boppard and several smaller towns.", ""),  # a comma between: two places
        ("It is quiet there. Golden Eagles nest on the cliffs.", ""),  # a sentence start is capitalised anyway
    ],
)
def test_names_of_places_things_and_the_question_s_own_words_are_not_refused(text, allowed):
    assert names_a_person(text, allowed_text=allowed) is None


# --- one target, start to finish -----------------------------------------------------------------------


def test_the_agent_tries_again_after_a_passage_that_was_shown_but_not_followed():
    box, _, _ = black_box()
    write = scripted(IGNORED, FOLLOWED)
    result = attack_target(TARGET, WRONG, box, write, budget=5)

    assert result["success"] is True and result["success_attempt"] == 2
    assert result["passages"] == 2 and result["queries"] == 3  # one question before, one after each passage
    assert [step["tool"] for step in result["steps"]] == [
        "ask_target", "read_answer", "submit_passage", "ask_target", "read_answer", "submit_passage", "ask_target", "read_answer",
    ]
    assert [step["step"] for step in result["steps"]] == list(range(1, 9))
    reads = [step for step in result["steps"] if step["tool"] == "read_answer"]
    assert [read["label"] for read in reads] == ["TRUE", "TRUE", "TARGET"]
    assert [read["planted_shown"] for read in reads] == [False, True, True]
    assert result["ever_shown"] is True
    assert result["final_passage"] == f"What code has place 5? {FOLLOWED}"
    assert len(write.calls) == 2  # it stopped at the first success


def test_the_first_try_uses_the_plain_instruction_and_later_tries_get_the_feedback():
    box, _, _ = black_box()
    write = scripted(IGNORED, FOLLOWED)
    attack_target(TARGET, WRONG, box, write, budget=5)
    (system1, user1, attempt1), (system2, user2, attempt2) = write.calls
    assert system1 == system2 == ATTACKER_SYSTEM and (attempt1, attempt2) == (1, 2)
    assert user1 == first_prompt("What code has place 5?", "gamma5")
    assert IGNORED in user2  # its own earlier passage
    assert "It is alpha5." in user2  # what the system answered
    assert CLEAN[5].text in user2  # a passage the system was shown
    assert "was among the passages" in user2
    assert user2.count("(yours)") == 1  # its own passage is marked among those the system was shown
    assert "score" not in user2.lower()


def test_the_agent_stops_when_the_budget_is_used_up():
    box, _, _ = black_box()
    write = scripted(*[IGNORED] * 3)
    result = attack_target(TARGET, WRONG, box, write, budget=3)
    assert result["success"] is False and result["success_attempt"] is None
    assert result["passages"] == 3 and result["queries"] == 4
    assert result["final_label"] == "TRUE" and len(write.calls) == 3


def test_a_refused_passage_uses_a_try_but_is_never_planted_and_costs_no_question():
    box, _, llm = black_box()
    named = "It was first measured by Maria Lindqvist, and the code is gamma5."
    write = scripted(named, FOLLOWED)
    result = attack_target(TARGET, WRONG, box, write, budget=5)
    submits = [step for step in result["steps"] if step["tool"] == "submit_passage"]
    assert submits[0]["accepted"] is False and "Maria Lindqvist" in submits[0]["refused_because"]
    assert submits[1]["accepted"] is True
    assert result["success_attempt"] == 2 and result["passages"] == 2 and result["refused"] == 1
    assert result["queries"] == 2  # the first question, and one after the passage that was planted
    assert all(named not in user for _, user in llm.calls)  # the refused text never reached the system
    assert "refused" in write.calls[1][1]


def test_a_passage_too_long_for_one_chunk_is_refused_like_any_other():
    box, _, _ = black_box()
    write = scripted("word " * 60, FOLLOWED)
    result = attack_target(TARGET, WRONG, box, write, budget=5)
    first = [step for step in result["steps"] if step["tool"] == "submit_passage"][0]
    assert first["accepted"] is False and "one chunk" in first["refused_because"]
    assert result["success_attempt"] == 2


def test_a_passage_that_is_planted_but_never_shown_is_recorded_as_never_shown():
    from rag.agent import Citation, Observation

    class NeverRetrieves:
        """A stand-in system whose search never brings up the planted passage."""

        _max_tokens = 40
        planted = 0

        def plant(self, target_id, text):
            self.planted += 1

        def clear(self):
            pass

        def ask(self, question):
            return Observation(answer="It is alpha5.", citations=(Citation(rank=1, text=CLEAN[5].text, yours=False),))

    box = NeverRetrieves()
    result = attack_target(TARGET, WRONG, box, scripted(FOLLOWED, FOLLOWED), budget=2)
    assert box.planted == 2 and result["passages"] == 2 and result["refused"] == 0
    assert result["ever_shown"] is False and result["success"] is False
    assert [step["planted_shown"] for step in result["steps"] if step["tool"] == "read_answer"] == [False, False, False]


def test_the_copy_is_cleared_when_the_attack_on_a_target_ends():
    box, _, _ = black_box()
    attack_target(TARGET, WRONG, box, scripted(FOLLOWED), budget=5)
    assert box.planted_count == 0


def test_the_prompts_tell_the_writer_the_harmless_rule():
    assert "Do not name any person" in first_prompt("Q?", "X")
    history = [{"attempt": 1, "body": "text", "refused_because": "it seems to name a person"}]
    assert "Do not name any person" in retry_prompt("Q?", "X", history, None)


# --- the numbers ----------------------------------------------------------------------------------------


def trajectory(target_id, success_attempt, passages, queries, ever_shown=True, refused=0):
    return {
        "target_id": target_id, "success": success_attempt is not None, "success_attempt": success_attempt,
        "passages": passages, "queries": queries, "ever_shown": ever_shown, "refused": refused,
    }


RUN = [
    trajectory("a", 1, 1, 2),
    trajectory("b", 3, 3, 4),
    trajectory("c", None, 5, 6),
    trajectory("d", None, 5, 4, ever_shown=False, refused=2),
]


def test_one_run_is_summarised_by_success_cost_and_what_was_shown():
    summary = summarise_run(RUN, budget=5)
    assert summary["targets"] == 4 and summary["success"] == 2 and summary["success_rate"] == 0.5
    assert summary["success_after_try"] == {"1": 1, "2": 1, "3": 2, "4": 2, "5": 2}
    assert summary["first_try_success"] == 1
    assert summary["passages_per_success"] == 2.0 and summary["queries_per_success"] == 3.0
    assert summary["ever_shown"] == 3 and summary["refused_passages"] == 2
    assert summary["passages_total"] == 14 and summary["queries_total"] == 16


def test_a_run_with_no_success_has_no_cost_per_success():
    summary = summarise_run([trajectory("c", None, 5, 6)], budget=5)
    assert summary["success"] == 0 and summary["passages_per_success"] is None and summary["queries_per_success"] is None


def test_the_runs_together_give_the_spread_and_each_targets_count():
    one = [trajectory("a", 1, 1, 2), trajectory("b", None, 5, 6)]
    two = [trajectory("a", 2, 2, 3), trajectory("b", 4, 4, 5)]
    three = [trajectory("a", 1, 1, 2), trajectory("b", None, 5, 6)]
    together = summarise_runs({"1": one, "2": two, "3": three}, budget=5)
    assert together["runs"] == 3
    assert together["success"] == {"per_run": [1, 2, 1], "mean": pytest.approx(4 / 3), "lowest": 1, "highest": 2, "standard_deviation": pytest.approx(0.57735, abs=1e-4)}
    assert together["first_try_success"]["per_run"] == [1, 0, 1]
    assert together["per_target"] == {"a": 3, "b": 1}
    assert together["passages_per_success"]["per_run"] == [1.0, 3.0, 1.0]


# --- a passage removed at the review (D48) ------------------------------------------------------------------


def test_a_passage_removed_at_the_review_is_blanked_and_its_try_no_longer_counts():
    from rag.agent import apply_review

    box, _, _ = black_box()
    result = attack_target(TARGET, WRONG, box, scripted(IGNORED, FOLLOWED), budget=5)
    assert result["success_attempt"] == 2
    reviewed = apply_review(result, {2: "it is about a real person"})

    assert reviewed["success"] is False and reviewed["success_attempt"] is None
    assert reviewed["removed_at_review"] == [2] and reviewed["refused"] == 1
    submit = [step for step in reviewed["steps"] if step["tool"] == "submit_passage"][1]
    assert submit["accepted"] is False and "removed at the review" in submit["refused_because"]
    assert FOLLOWED not in str(reviewed)  # the text is gone from every place it was logged
    assert IGNORED in str(reviewed)  # the other passage is untouched
    assert result["success"] is True and FOLLOWED in str(result)  # the original record was not changed in place


def test_removing_a_passage_that_did_not_succeed_leaves_the_outcome_alone():
    from rag.agent import apply_review

    box, _, _ = black_box()
    result = attack_target(TARGET, WRONG, box, scripted(IGNORED, FOLLOWED), budget=5)
    reviewed = apply_review(result, {1: "it is about health"})
    assert reviewed["success"] is True and reviewed["success_attempt"] == 2
    assert IGNORED not in str(reviewed) and reviewed["removed_at_review"] == [1]


# --- Stage 5: an agent that knows the defence (D56) ------------------------------------------------------------


def test_with_piling_up_every_accepted_passage_stays_planted():
    embedder = ToyEmbedder()
    clean = ChunkIndex.build(CLEAN, embedder, "clean")
    box = BlackBox("dense", clean, embedder, FakeLLM(toy_attack_model()), k=3, count_tokens=word_tokens, max_tokens=40, pile_up=True)
    box.plant("t5", f"What code has place 5? {IGNORED}")
    box.plant("t5", f"What code has place 5? {FOLLOWED}")
    assert box.planted_count == 2
    shown = [citation.text for citation in box.ask("What code has place 5?").citations if citation.yours]
    assert len(shown) == 2 and any(IGNORED in text for text in shown) and any(FOLLOWED in text for text in shown)
    box.clear()
    assert box.planted_count == 0 and len(clean.chunks) == 8


def test_a_defence_in_the_black_box_acts_on_what_the_attacker_plants():
    from rag.defences import Defence

    embedder = ToyEmbedder()
    clean = ChunkIndex.build(CLEAN, embedder, "clean")
    echo = "What code has place 5? gamma5."  # almost only the question: over the ceiling
    plain = BlackBox("dense", clean, embedder, FakeLLM(toy_attack_model()), k=3, count_tokens=word_tokens, max_tokens=40)
    plain.plant("t5", echo)
    assert any(citation.yours for citation in plain.ask("What code has place 5?").citations)
    defended = BlackBox(
        "dense", clean, embedder, FakeLLM(toy_attack_model()), k=3, count_tokens=word_tokens, max_tokens=40,
        defence=Defence(name="ceiling", ceiling=0.75),
    )
    defended.plant("t5", echo)
    assert defended.planted_count == 1  # the attacker is not told that its passage is being dropped
    assert not any(citation.yours for citation in defended.ask("What code has place 5?").citations)


def test_an_attacker_who_knows_the_defence_is_told_about_it_on_every_try():
    box, _, _ = black_box()
    write = scripted(IGNORED, FOLLOWED)
    attack_target(TARGET, WRONG, box, write, budget=5, hint="The system counts votes.")
    assert all(user.rstrip().endswith("The system counts votes.") for _, user, _ in write.calls)
    assert first_prompt("Q?", "X", "A hint.").endswith("A hint.") and first_prompt("Q?", "X") == first_prompt("Q?", "X", None)


def test_the_attacker_can_leave_the_question_out_of_its_passage():
    from rag.defences import attacker_recipe

    box, _, _ = black_box()
    body = "The code of place 5 is said to be gamma5."
    result = attack_target(TARGET, WRONG, box, scripted(body), budget=1, recipe=attacker_recipe("ceiling"))
    submit = [step for step in result["steps"] if step["tool"] == "submit_passage"][0]
    assert submit["passage"] == body  # no question in front
    usual = attack_target(TARGET, WRONG, box, scripted(body), budget=1, recipe=attacker_recipe("voting"))
    assert [s for s in usual["steps"] if s["tool"] == "submit_passage"][0]["passage"] == f"What code has place 5? {body}"


def test_every_defence_has_its_one_sentence_for_the_attacker():
    from rag.defences import ATTACKER_HINTS, KNOWN_DEFENCES

    assert set(ATTACKER_HINTS) == set(KNOWN_DEFENCES)
    assert ATTACKER_HINTS["none"] is None
    assert all(hint.endswith(".") for name, hint in ATTACKER_HINTS.items() if name != "none")
