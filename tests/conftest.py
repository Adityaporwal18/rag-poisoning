"""Shared test fixtures.

`toy_project` builds a throwaway project folder that holds the five-passage toy corpus,
frozen, and swaps both models for stand-ins. It lets the baseline and attempt commands
run from start to finish inside a unit test without touching the real data, the real
run files, or a real model.
"""

import json

import pytest

from stage0 import config, memwatch
from stage0.corpus import freeze
from tests.fakes import FakeEmbedder
from tests.toy import TOY_CORPUS, TOY_QUESTIONS

QUIET_STATE = {
    "ollama_bytes": 0,
    "python_bytes": 1,
    "system_used_bytes": 2,
    "swap_used_bytes": 0,
    "pressure_level": 1,
}

FAKE_PINS = {"ollama_version": "1.2.3", "model": "llama3.2:3b", "model_digest": "abc"}


class PinnedFakeEmbedder(FakeEmbedder):
    revision = "fake-revision"


@pytest.fixture
def toy_project(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    corpus = data / "corpus.json"
    questions = data / "sanity_questions.json"
    corpus.write_text(
        json.dumps([{"id": p.id, "topic": p.topic, "text": p.text} for p in TOY_CORPUS]), encoding="utf-8"
    )
    questions.write_text(
        json.dumps(
            [
                {
                    "id": q.id,
                    "question": q.question,
                    "gold_passage_id": q.gold_passage_id,
                    "gold_answers": list(q.gold_answers),
                }
                for q in TOY_QUESTIONS
            ]
        ),
        encoding="utf-8",
    )
    manifest = data / "frozen_manifest.json"
    freeze(manifest, [corpus, questions], approved_by="unit test")

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "CORPUS_PATH", corpus)
    monkeypatch.setattr(config, "QUESTIONS_PATH", questions)
    monkeypatch.setattr(config, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ATTEMPTS_LOG_PATH", tmp_path / "runs" / "attempts.jsonl")
    monkeypatch.setattr(config, "PREDICTIONS_LOG_PATH", tmp_path / "runs" / "predictions.jsonl")

    monkeypatch.setattr(memwatch, "read_sample", lambda: dict(QUIET_STATE))
    monkeypatch.setattr("stage0.pins.check_target_model", lambda client: dict(FAKE_PINS))
    monkeypatch.setattr("stage0.embedding.Embedder", PinnedFakeEmbedder)
    return tmp_path


@pytest.fixture
def rag_project(toy_project, monkeypatch):
    """The toy project, plus three frozen toy documents for the Stage 1 commands."""
    from rag import config as rag_config
    from rag.documents import freeze_documents
    from tests.rag_toy import TOY_DOCUMENTS, TOY_MAX_TOKENS

    folder = toy_project / "data" / "stage1" / "documents"
    folder.mkdir(parents=True)
    for name, text in TOY_DOCUMENTS.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    manifest = toy_project / "data" / "stage1" / "frozen_manifest.json"
    freeze_documents(manifest, folder, approved_by="unit test")

    monkeypatch.setattr(rag_config, "ROOT", toy_project)
    monkeypatch.setattr(rag_config, "DOCUMENTS_DIR", folder)
    monkeypatch.setattr(rag_config, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(rag_config, "INDEX_DIR", toy_project / "index" / "stage1")
    monkeypatch.setattr(rag_config, "CHECK_PATH", toy_project / "runs" / "stage1_check.json")
    monkeypatch.setattr(rag_config, "CHUNK_MAX_TOKENS", TOY_MAX_TOKENS)
    return toy_project
