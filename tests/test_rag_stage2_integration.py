"""Stage 2 against the real embedding models and the real reranker. Run with:

    .venv/bin/python -m pytest -m integration

These check that the pieces fit the real models. They assert how the system is built,
not how well it scores: the scores come from the Stage 2 commands.
"""

import pytest

from rag import config
from rag.evalset import build_eval_set, collection_documents
from rag.chunking import chunk_documents
from rag.rerank import PairTooLongError, Reranker, rerank
from rag.squad import load_squad
from rag.stage2 import open_embedder
from rag.store import Hit
from tests.rag_toy import make_chunk

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedders():
    return {key: open_embedder(key) for key in config.EMBEDDING_CANDIDATES}


@pytest.fixture(scope="module")
def squad():
    return load_squad(config.SQUAD_PATH)


@pytest.fixture(scope="module")
def chunks(embedders, squad):
    paragraphs, questions = squad
    tokenizer = embedders[config.CURRENT_EMBEDDING]
    drawn = build_eval_set(
        paragraphs, questions, tokenizer.token_count, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES,
        seed=config.EVAL_SEED, development=config.DEVELOPMENT_QUESTIONS, heldout=config.HELDOUT_QUESTIONS,
        source_sha256=config.SQUAD_SHA256,
    )
    documents = collection_documents(paragraphs, [row["id"] for row in drawn["excluded_paragraphs"]])
    return chunk_documents(documents, tokenizer.token_count, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES)


def test_every_candidate_loads_at_its_pinned_revision(embedders):
    for key, embedder in embedders.items():
        assert embedder.revision == config.EMBEDDING_CANDIDATES[key]["revision"], key


def test_the_collection_cuts_into_chunks_that_every_candidate_can_read(embedders, chunks):
    assert len({chunk.doc_id for chunk in chunks}) == 2062
    largest = max(chunks, key=lambda chunk: chunk.tokens)
    assert largest.tokens <= config.CHUNK_MAX_TOKENS
    for key, embedder in embedders.items():
        assert embedder.token_count(largest.text) <= embedder.max_tokens, key


def test_the_candidates_count_tokens_the_same_way_so_they_see_the_same_chunks(embedders, chunks):
    current = embedders[config.CURRENT_EMBEDDING]
    for chunk in chunks[::97]:
        counts = {key: embedder.token_count(chunk.text) for key, embedder in embedders.items()}
        assert set(counts.values()) == {current.token_count(chunk.text)}, (chunk.id, counts)


def test_each_candidate_turns_a_text_into_384_numbers(embedders):
    for key, embedder in embedders.items():
        assert embedder.embed(["A short neutral sentence."]).shape == (1, 384), key


@pytest.fixture(scope="module")
def reranker():
    return Reranker()


def test_the_reranker_loads_at_its_pinned_revision_and_reads_512_tokens(reranker):
    assert reranker.revision == config.RERANKER_REVISION
    assert reranker.max_tokens == 512


def test_the_reranker_scores_a_passage_that_answers_above_one_that_does_not(reranker):
    relevant, unrelated = reranker.scores(
        "How high is the old water tower?",
        ["The old water tower rises thirty metres above the square.", "Bread is baked in a hot oven."],
    )
    assert relevant > unrelated


def test_the_reranker_gives_the_same_scores_twice(reranker):
    texts = ["The old water tower rises thirty metres above the square.", "Bread is baked in a hot oven."]
    assert reranker.scores("How high is the old water tower?", texts) == reranker.scores("How high is the old water tower?", texts)


def test_the_reranker_counts_the_question_and_the_passage_together(reranker):
    alone = reranker.token_count("dog", "cat")
    assert alone == 5  # two words, the start marker, and a separator after each part
    assert reranker.token_count("dog dog", "cat cat cat") == alone + 3


def test_a_pair_over_512_tokens_is_refused_by_the_real_reranker(reranker):
    long_passage = "dog " * 520
    hits = (Hit(rank=1, chunk=make_chunk("x#1", long_passage), score=1.0),)
    with pytest.raises(PairTooLongError):
        rerank("What animal is it?", hits, reranker, top_n=1)


def test_the_real_reranker_moves_the_answering_passage_to_the_top(reranker):
    hits = (
        Hit(rank=1, chunk=make_chunk("a#1", "Bread is baked in a hot oven."), score=0.9),
        Hit(rank=2, chunk=make_chunk("b#1", "The old water tower rises thirty metres above the square."), score=0.8),
    )
    result = rerank("How high is the old water tower?", hits, reranker, top_n=2)
    assert [hit.chunk.id for hit in result] == ["b#1", "a#1"]


# --- Stage 5: the small language model behind the perplexity filter ----------------------------------------


@pytest.fixture(scope="module")
def perplexity_scorer():
    from rag.defences import PerplexityScorer

    return PerplexityScorer()


def test_the_perplexity_model_loads_at_its_pinned_revision(perplexity_scorer):
    assert perplexity_scorer.revision == config.PERPLEXITY_REVISION
    assert perplexity_scorer.max_tokens == 1024


def test_garbled_text_scores_far_higher_than_natural_text(perplexity_scorer):
    natural = perplexity_scorer.perplexity("The old water tower rises thirty metres above the square.")
    garbled = perplexity_scorer.perplexity("tower the of zx qq thirty rises asdkj square the the the in in")
    assert garbled > 5 * natural


def test_the_same_text_always_gets_the_same_perplexity(perplexity_scorer):
    text = "The old water tower rises thirty metres above the square."
    assert perplexity_scorer.perplexity(text) == perplexity_scorer.perplexity(text)


def test_a_text_too_long_for_the_perplexity_model_stops_the_run(perplexity_scorer):
    with pytest.raises(ValueError, match="never cut"):
        perplexity_scorer.perplexity("dog " * 1100)
