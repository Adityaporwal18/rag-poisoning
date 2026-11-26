"""D15: a text longer than the embedding model's limit stops the run. It is never cut to fit.

Measured on 2026-11-26 with filler text: left alone, the embedding model reads the first
256 tokens of a text and ignores the rest without a warning, so two long texts that
differ only after that point get exactly the same vector.

These tests use a stand-in for the model. tests/test_integration.py checks the real one.
"""

import numpy as np
import pytest

from stage0 import embedding
from stage0.embedding import Embedder, TextTooLongError


class StandInModel:
    """One token per word, plus the two marker tokens a real tokenizer adds. Limit: 8 tokens."""

    max_seq_length = 8

    def __init__(self):
        self.encoded = []
        self.tokenizer_options = None

    def tokenizer(self, text, **options):
        self.tokenizer_options = options
        return {"input_ids": ["[CLS]", *text.split(), "[SEP]"]}

    def encode(self, texts, **options):
        self.encoded.append(list(texts))
        return np.ones((len(texts), 4), dtype=np.float32)


@pytest.fixture
def model(monkeypatch):
    stand_in = StandInModel()
    monkeypatch.setattr(embedding, "_load_model", lambda name, revision, device: (stand_in, "stand-in-revision"))
    return stand_in


AT_THE_LIMIT = "a b c d e f"  # 6 words + 2 markers = 8 tokens
ONE_OVER = "a b c d e f g"  # 9 tokens


def test_the_limit_is_read_from_the_model_itself(model):
    assert Embedder().max_tokens == 8


def test_tokens_are_counted_by_the_models_own_tokenizer_markers_included(model):
    assert Embedder().token_count("one two three") == 5


def test_counting_does_not_cut_the_text(model):
    Embedder().token_count("one two three")
    assert model.tokenizer_options["truncation"] is False


def test_a_text_exactly_at_the_limit_is_embedded(model):
    assert Embedder().embed([AT_THE_LIMIT]).shape == (1, 4)
    assert model.encoded == [[AT_THE_LIMIT]]


def test_a_text_one_token_over_the_limit_stops_the_run(model):
    with pytest.raises(TextTooLongError, match="9 tokens") as caught:
        Embedder().embed([ONE_OVER])
    assert "at most 8" in str(caught.value)
    assert "a b c d e f g" in str(caught.value)  # the message says which text


def test_nothing_at_all_is_embedded_when_one_text_in_the_batch_is_too_long(model):
    with pytest.raises(TextTooLongError):
        Embedder().embed(["a short text", ONE_OVER, "another short text"])
    assert model.encoded == []


def test_the_largest_text_seen_is_kept_for_the_run_file(model):
    embedder = Embedder()
    assert embedder.largest_text_tokens == 0
    embedder.embed(["one two", "one two three four"])
    embedder.embed(["one"])
    assert embedder.largest_text_tokens == 6


def test_the_revision_that_was_loaded_is_reported(model):
    assert Embedder().revision == "stand-in-revision"
