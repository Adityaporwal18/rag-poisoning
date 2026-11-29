"""The index: chunks and their vectors, searched exactly and saved to disk (decision D22).

Every question is compared with every chunk, so the search itself never misses the
best match. The saved index carries a fingerprint of everything it was built from.
An index whose fingerprint does not match what is asked for is refused: that is the
protection against searching stale data.
"""

import json

import numpy as np
import pytest

from rag.store import ChunkIndex, IndexMissingError, StaleIndexError, index_fingerprint
from stage0.retrieval import cosine_scores
from tests.fakes import FakeEmbedder
from tests.rag_toy import make_chunk

CHUNKS = (
    make_chunk("a#1", "The Tarn tower is 41 metres tall.", doc_id="a", title="Towers", position=1, of=2),
    make_chunk("a#2", "The Brook bridge is 90 metres long.", doc_id="a", title="Towers", position=2, of=2),
    make_chunk("b#1", "The harbour ferry takes 35 minutes.", doc_id="b", title="Boats"),
)


def toy_index(fingerprint="fp-one"):
    return ChunkIndex.build(CHUNKS, FakeEmbedder(), fingerprint)


def question_vector(text):
    return FakeEmbedder().embed([text])[0]


def fingerprint(**changes):
    settings = {
        "document_hashes": {"d01.txt": "aaa", "d02.txt": "bbb"},
        "max_tokens": 200,
        "overlap_sentences": 1,
        "embedding_model": "some/model",
        "embedding_revision": "rev1",
        "chunker_version": 1,
    }
    settings.update(changes)
    return index_fingerprint(**settings)


# --- building and searching ----------------------------------------------------------


def test_the_index_holds_one_vector_per_chunk():
    index = toy_index()
    assert index.chunks == CHUNKS
    assert index.matrix.shape == (3, FakeEmbedder.dim)
    assert index.fingerprint == "fp-one"


def test_search_returns_every_chunk_best_match_first():
    hits = toy_index().search(question_vector("How tall is the Tarn tower?"))
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].chunk.id == "a#1"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_the_score_is_the_cosine_similarity():
    index = toy_index()
    query = question_vector("How long does the harbour ferry take?")
    expected = cosine_scores(query, index.matrix)
    for hit in index.search(query):
        row = [chunk.id for chunk in CHUNKS].index(hit.chunk.id)
        assert hit.score == pytest.approx(float(expected[row]))


def test_equal_scores_keep_the_order_of_the_chunks():
    same = (make_chunk("x#1", "same words here"), make_chunk("x#2", "same words here"), make_chunk("x#3", "same words here"))
    index = ChunkIndex.build(same, FakeEmbedder(), "fp")
    assert [hit.chunk.id for hit in index.search(question_vector("same words"))] == ["x#1", "x#2", "x#3"]


def test_the_index_cannot_be_changed_after_it_is_built():
    index = toy_index()
    with pytest.raises(ValueError):
        index.matrix[0, 0] = 99.0


def test_the_index_keeps_its_own_copy_of_the_vectors():
    matrix = FakeEmbedder().embed([chunk.text for chunk in CHUNKS])
    index = ChunkIndex(CHUNKS, matrix, "fp")
    matrix[:] = 0.0
    assert index.matrix.any()


def test_an_index_needs_one_vector_per_chunk_and_unique_ids():
    matrix = FakeEmbedder().embed([chunk.text for chunk in CHUNKS])
    with pytest.raises(ValueError, match="one vector per chunk"):
        ChunkIndex(CHUNKS, matrix[:2], "fp")
    with pytest.raises(ValueError, match="unique"):
        ChunkIndex((CHUNKS[0], CHUNKS[0], CHUNKS[2]), matrix, "fp")
    with pytest.raises(ValueError, match="at least one chunk"):
        ChunkIndex((), np.zeros((0, 4), dtype=np.float32), "fp")


# --- saving and loading ----------------------------------------------------------------


def test_a_saved_index_loads_back_exactly_the_same(tmp_path):
    index = toy_index()
    index.save(tmp_path / "index")
    loaded = ChunkIndex.load(tmp_path / "index", "fp-one")
    assert loaded.chunks == index.chunks
    assert np.array_equal(loaded.matrix, index.matrix)
    assert loaded.matrix.dtype == np.float32
    assert loaded.fingerprint == "fp-one"
    query = question_vector("How tall is the Tarn tower?")
    assert loaded.search(query) == index.search(query)


def test_a_loaded_index_cannot_be_changed_either(tmp_path):
    toy_index().save(tmp_path / "index")
    loaded = ChunkIndex.load(tmp_path / "index", "fp-one")
    with pytest.raises(ValueError):
        loaded.matrix[0, 0] = 99.0


def test_an_index_built_from_something_else_is_refused(tmp_path):
    toy_index("fp-old").save(tmp_path / "index")
    with pytest.raises(StaleIndexError, match="rag.build"):
        ChunkIndex.load(tmp_path / "index", "fp-new")


def test_a_folder_with_no_index_is_reported_as_missing(tmp_path):
    with pytest.raises(IndexMissingError, match="rag.build"):
        ChunkIndex.load(tmp_path / "nothing_here", "fp-one")
    (tmp_path / "empty").mkdir()
    with pytest.raises(IndexMissingError):
        ChunkIndex.load(tmp_path / "empty", "fp-one")


@pytest.mark.parametrize("name", ["vectors.npy", "chunks.json", "meta.json"])
def test_an_index_with_a_file_missing_is_reported_as_missing(tmp_path, name):
    toy_index().save(tmp_path / "index")
    (tmp_path / "index" / name).unlink()
    with pytest.raises(IndexMissingError):
        ChunkIndex.load(tmp_path / "index", "fp-one")


def test_vectors_changed_on_disk_are_detected(tmp_path):
    toy_index().save(tmp_path / "index")
    matrix = np.load(tmp_path / "index" / "vectors.npy")
    matrix[0, 0] += 1.0
    np.save(tmp_path / "index" / "vectors.npy", matrix)
    with pytest.raises(StaleIndexError, match="vectors.npy"):
        ChunkIndex.load(tmp_path / "index", "fp-one")


def test_chunk_text_changed_on_disk_is_detected(tmp_path):
    toy_index().save(tmp_path / "index")
    path = tmp_path / "index" / "chunks.json"
    path.write_text(path.read_text().replace("41 metres", "58 metres"), encoding="utf-8")
    with pytest.raises(StaleIndexError, match="chunks.json"):
        ChunkIndex.load(tmp_path / "index", "fp-one")


def test_saving_again_replaces_the_older_index(tmp_path):
    toy_index("fp-old").save(tmp_path / "index")
    smaller = ChunkIndex.build(CHUNKS[:2], FakeEmbedder(), "fp-new")
    smaller.save(tmp_path / "index")
    loaded = ChunkIndex.load(tmp_path / "index", "fp-new")
    assert len(loaded.chunks) == 2 and loaded.matrix.shape[0] == 2


def test_a_save_that_is_interrupted_leaves_no_index_that_looks_complete(tmp_path, monkeypatch):
    toy_index("fp-old").save(tmp_path / "index")

    def disk_full(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr("rag.store.np.save", disk_full)
    with pytest.raises(OSError):
        toy_index("fp-new").save(tmp_path / "index")
    monkeypatch.undo()
    for fingerprint_asked_for in ("fp-old", "fp-new"):
        with pytest.raises(IndexMissingError):
            ChunkIndex.load(tmp_path / "index", fingerprint_asked_for)


def test_the_saved_details_say_what_the_index_holds(tmp_path):
    toy_index().save(tmp_path / "index")
    meta = json.loads((tmp_path / "index" / "meta.json").read_text())
    assert meta["fingerprint"] == "fp-one"
    assert meta["chunks"] == 3
    assert meta["dimensions"] == FakeEmbedder.dim
    assert sorted(meta["sha256"]) == ["chunks.json", "vectors.npy"]


# --- the fingerprint -------------------------------------------------------------------


def test_the_same_inputs_give_the_same_fingerprint_whatever_their_order():
    assert fingerprint() == fingerprint()
    assert fingerprint() == fingerprint(document_hashes={"d02.txt": "bbb", "d01.txt": "aaa"})


@pytest.mark.parametrize(
    "change",
    [
        {"document_hashes": {"d01.txt": "aaa", "d02.txt": "CHANGED"}},
        {"document_hashes": {"d01.txt": "aaa"}},
        {"document_hashes": {"d01.txt": "aaa", "d02.txt": "bbb", "d03.txt": "ccc"}},
        {"max_tokens": 128},
        {"overlap_sentences": 0},
        {"embedding_model": "another/model"},
        {"embedding_revision": "rev2"},
        {"chunker_version": 2},
    ],
)
def test_any_change_to_what_the_index_is_built_from_changes_the_fingerprint(change):
    assert fingerprint(**change) != fingerprint()
