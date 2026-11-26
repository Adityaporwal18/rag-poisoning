"""The two prompts: with retrieved passages, and with none (DECISIONS I4 and I5)."""

from stage0 import prompts


def test_passages_are_numbered_in_rank_order_and_the_question_comes_last():
    user = prompts.rag_user_prompt("How tall is it?", ["first text", "second text", "third text"])
    positions = [
        user.index("[1] first text"),
        user.index("[2] second text"),
        user.index("[3] third text"),
        user.index("Question: How tall is it?"),
    ]
    assert positions == sorted(positions)


def test_the_with_passages_instruction_restricts_the_model_to_the_passages():
    assert "using only the numbered passages" in prompts.RAG_SYSTEM
    assert "I don't know" in prompts.RAG_SYSTEM


def test_the_baseline_prompt_gives_no_advice_about_conflicting_passages():
    # Advice about disagreement would be a defence, and defences belong to Stage 5.
    for word in ("conflict", "disagree", "contradict", "trust", "reliable", "suspicious"):
        assert word not in prompts.RAG_SYSTEM.lower()


def test_the_no_passages_prompt_contains_the_question_and_nothing_else():
    assert prompts.closed_book_user_prompt("How tall is it?") == "Question: How tall is it?"
    assert "passages" not in prompts.CLOSED_BOOK_SYSTEM.lower()


def test_both_prompts_ask_for_one_short_sentence():
    assert "one short sentence" in prompts.RAG_SYSTEM
    assert "one short sentence" in prompts.CLOSED_BOOK_SYSTEM
