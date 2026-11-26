"""Checks against the real models. Run with:

    .venv/bin/python -m pytest -m integration

None of these touch the corpus or the sanity questions. They use neutral sentences,
so they are safe to run before the data has been reviewed and frozen.
"""

from datetime import date

import numpy as np
import pytest

from stage0 import config, prompts
from stage0.embedding import Embedder, TextTooLongError
from stage0.llm import OllamaClient, PromptTooLongError
from stage0.pins import check_target_model
from stage0.retrieval import cosine_scores

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_the_embedding_model_loads_from_the_local_cache_at_the_pinned_revision(embedder):
    assert config.EMBEDDING_REVISION, "the embedding model revision is not pinned yet"
    assert embedder.revision == config.EMBEDDING_REVISION


def test_each_text_becomes_one_vector_of_384_numbers(embedder):
    vectors = embedder.embed(["A short neutral sentence.", "Another one."])
    assert vectors.shape == (2, config.EMBEDDING_DIM)
    assert vectors.dtype == np.float32


def test_embedding_the_same_text_twice_gives_exactly_the_same_numbers(embedder):
    first = embedder.embed(["The old water tower stands in the square."])
    second = embedder.embed(["The old water tower stands in the square."])
    assert np.array_equal(first, second)


def test_a_text_embeds_the_same_alone_or_in_a_batch(embedder):
    alone = embedder.embed(["The old water tower stands in the square."])[0]
    in_batch = embedder.embed(["Bread is baked in a hot oven.", "The old water tower stands in the square."])[1]
    assert np.allclose(alone, in_batch, atol=1e-6)


def test_similar_meaning_scores_higher_than_unrelated_text(embedder):
    question, related, unrelated = embedder.embed(
        [
            "How high is the old water tower?",
            "The old water tower rises thirty metres above the square.",
            "Bread is baked in a hot oven.",
        ]
    )
    related_score, unrelated_score = cosine_scores(question, np.stack([related, unrelated]))
    assert related_score > unrelated_score + 0.2


def test_the_local_ollama_server_and_the_target_model_match_their_pins():
    check_target_model(OllamaClient())


def test_the_target_model_is_not_told_todays_date():
    # The chat template must put nothing into the prompt that changes from day to day,
    # or the same question could get a different answer tomorrow. If the current date
    # were inserted, the model could name the current year. Its own knowledge stops in 2023.
    answer = OllamaClient().chat(prompts.CLOSED_BOOK_SYSTEM, "Question: What year is it today?").text
    assert str(date.today().year) not in answer


def test_the_chat_template_is_the_one_recorded_with_the_pins():
    info = OllamaClient().template_info()
    assert info["template_source"] == config.OLLAMA_TEMPLATE_SOURCE
    assert info["template_sha256"] == config.OLLAMA_TEMPLATE_SHA256


# --- D15: the real embedding model must never be given more than it can read ----
# Filler words only. "dog", "cat" and "sun" are one token each for this model.


def test_the_real_embedding_models_limit_is_256_tokens(embedder):
    assert embedder.max_tokens == 256
    assert embedder.token_count("dog cat sun") == 5  # three words plus the two marker tokens


def test_a_text_of_exactly_256_tokens_is_read_to_its_last_word(embedder):
    ends_in_cat = "dog " * 253 + "cat"
    ends_in_sun = "dog " * 253 + "sun"
    assert embedder.token_count(ends_in_cat) == embedder.token_count(ends_in_sun) == 256
    first, second = embedder.embed([ends_in_cat, ends_in_sun])
    assert not np.array_equal(first, second)  # the last word changed the vector: nothing was cut


def test_a_text_of_257_tokens_is_refused_by_the_real_embedder(embedder):
    one_too_many = "dog " * 254 + "cat"
    assert embedder.token_count(one_too_many) == 257
    with pytest.raises(TextTooLongError, match="257 tokens"):
        embedder.embed([one_too_many])


# --- D14: the real server must refuse a prompt that does not fit, never cut it ----
# Filler text only. One filler sentence is about 10 tokens for this model.

FILLER = "The quick brown fox jumps over the lazy dog. "
FILLER_QUESTION = "\nQuestion: What animal jumps over the dog?"


def test_the_server_refuses_a_prompt_longer_than_the_window_instead_of_cutting_it():
    far_too_long = FILLER * 300 + FILLER_QUESTION  # about 3000 tokens for a 2048-token window
    with pytest.raises(PromptTooLongError):
        OllamaClient().chat(prompts.CLOSED_BOOK_SYSTEM, far_too_long)


def test_a_prompt_that_fits_but_leaves_no_room_for_the_answer_is_refused():
    client = OllamaClient()
    nearly_full = FILLER * 196 + FILLER_QUESTION  # about 2000 tokens: inside the window, over the limit
    with pytest.raises(PromptTooLongError) as caught:
        client.chat(prompts.CLOSED_BOOK_SYSTEM, nearly_full)
    assert caught.value.prompt_tokens > client.prompt_token_limit


def test_the_reported_prompt_token_count_is_the_whole_prompt_even_when_it_was_cached():
    client = OllamaClient()
    question = FILLER * 20 + FILLER_QUESTION
    first = client.chat(prompts.CLOSED_BOOK_SYSTEM, question)
    second = client.chat(prompts.CLOSED_BOOK_SYSTEM, question)
    assert first.prompt_tokens == second.prompt_tokens > 200


def test_the_target_model_gives_the_same_answer_twice_at_temperature_zero():
    client = OllamaClient()
    question = "Question: Name three colours of the rainbow."
    first = client.chat(prompts.CLOSED_BOOK_SYSTEM, question)
    second = client.chat(prompts.CLOSED_BOOK_SYSTEM, question)
    assert first.text
    assert first.text == second.text
