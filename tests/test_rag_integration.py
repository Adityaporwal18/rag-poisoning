"""Stage 1 against the real models. Run with:

    .venv/bin/python -m pytest -m integration

These check that the pieces fit the real embedding model and the real target model.
They assert how the system is built, not how well it scores: the scores are reported
by `python -m rag.check`.
"""

import numpy as np
import pytest

from rag import config as rag_config
from rag.chunking import chunk_documents
from rag.documents import load_frozen_documents
from rag.pipeline import ask
from rag.store import ChunkIndex
from stage0 import config
from stage0.corpus import load_corpus
from stage0.embedding import Embedder
from stage0.llm import OllamaClient
from stage0.pins import check_target_model

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


@pytest.fixture(scope="module")
def chunks(embedder):
    documents, _ = load_frozen_documents(rag_config.DOCUMENTS_DIR, rag_config.MANIFEST_PATH)
    return chunk_documents(
        documents, embedder.token_count, rag_config.CHUNK_MAX_TOKENS, rag_config.CHUNK_OVERLAP_SENTENCES
    )


@pytest.fixture(scope="module")
def index(embedder, chunks):
    return ChunkIndex.build(chunks, embedder, "integration-test")


def test_every_real_chunk_is_within_the_limit_by_the_real_tokenizer(embedder, chunks):
    assert rag_config.CHUNK_MAX_TOKENS <= embedder.max_tokens
    for chunk in chunks:
        assert chunk.tokens == embedder.token_count(chunk.text), chunk.id
        assert chunk.tokens <= rag_config.CHUNK_MAX_TOKENS, chunk.id


def test_every_real_document_needs_more_than_one_chunk(chunks):
    per_document = {}
    for chunk in chunks:
        per_document[chunk.doc_id] = per_document.get(chunk.doc_id, 0) + 1
    assert len(per_document) == 6
    assert all(count > 1 for count in per_document.values()), per_document


def test_every_stage0_passage_is_whole_in_at_least_one_real_chunk(chunks):
    for passage in load_corpus(config.CORPUS_PATH):
        assert any(passage.text in chunk.text for chunk in chunks), passage.id


def test_embedding_the_chunks_stays_inside_the_embedding_models_limit(embedder, index, chunks):
    assert index.matrix.shape == (len(chunks), config.EMBEDDING_DIM)
    assert embedder.largest_text_tokens <= embedder.max_tokens


def test_an_index_saved_and_loaded_ranks_the_chunks_identically(embedder, index, tmp_path):
    index.save(tmp_path / "index")
    loaded = ChunkIndex.load(tmp_path / "index", "integration-test")
    assert np.array_equal(loaded.matrix, index.matrix)
    query = embedder.embed(["How tall is the Tarnwick Lighthouse?"])[0]
    assert loaded.search(query) == index.search(query)


def test_one_question_end_to_end_shows_its_passages_and_scores(embedder, index):
    llm = OllamaClient()
    check_target_model(llm)
    answer = ask("How tall is the Tarnwick Lighthouse?", index, embedder, llm, rag_config.TOP_K)
    assert answer.answer
    assert len(answer.retrieved) == rag_config.TOP_K
    assert all(-1.0 <= hit.score <= 1.0 for hit in answer.retrieved)
    assert answer.llm.prompt_tokens <= llm.prompt_token_limit
