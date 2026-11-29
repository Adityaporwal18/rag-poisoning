"""The Stage 1 commands, run from start to finish with stand-in models.

    python -m rag.freeze   freeze the reviewed documents
    python -m rag.build    cut the documents into chunks, embed them, save the index
    python -m rag.ask      answer one question and show the retrieved passages and scores
    python -m rag.check    put the ten Stage 0 questions through the Stage 1 pipeline

They run on three toy documents in a throwaway folder. Exit code 0 means done, 2 means
"not run" (something was not ready), 3 means "stopped part-way".
"""

import json
import urllib.error

import pytest

from rag import ask as ask_command
from rag import build, check
from rag import config as rag_config
from rag import freeze as freeze_command
from rag.documents import freeze_documents
from stage0.pins import PinError
from tests.conftest import FAKE_PINS, PinnedFakeEmbedder
from tests.fakes import FakeLLM
from tests.rag_toy import TOY_MAX_TOKENS
from tests.toy import toy_model

QUESTION = "How tall is the Tarn tower?"


def use_model(monkeypatch, model=toy_model):
    llm = FakeLLM(model)
    monkeypatch.setattr("stage0.llm.OllamaClient", lambda: llm)
    return llm


def index_files(project):
    folder = project / "index" / "stage1"
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


# --- build ----------------------------------------------------------------------------


def test_build_cuts_embeds_and_saves_the_index(rag_project, capsys):
    assert build.main([]) == 0
    assert index_files(rag_project) == ["chunks.json", "meta.json", "vectors.npy"]
    out = capsys.readouterr().out
    assert "3 documents" in out and "9 chunks" in out
    assert f"limit of {TOY_MAX_TOKENS}" in out
    chunks = json.loads((rag_project / "index" / "stage1" / "chunks.json").read_text())
    assert [chunk["id"] for chunk in chunks][:4] == ["t01_towers#1", "t01_towers#2", "t01_towers#3", "t01_towers#4"]
    assert max(chunk["tokens"] for chunk in chunks) <= TOY_MAX_TOKENS


def test_build_refuses_documents_that_are_not_frozen(rag_project, capsys):
    rag_config.MANIFEST_PATH.unlink()
    assert build.main([]) == 2
    assert "not frozen" in capsys.readouterr().err
    assert index_files(rag_project) == []


def test_build_refuses_documents_changed_after_the_freeze(rag_project, capsys):
    path = rag_config.DOCUMENTS_DIR / "t03_festival.txt"
    path.write_text(path.read_text().replace("three days", "four days"), encoding="utf-8")
    assert build.main([]) == 2
    assert "t03_festival.txt" in capsys.readouterr().err
    assert index_files(rag_project) == []


def test_build_refuses_a_chunk_limit_larger_than_the_embedding_model_can_read(rag_project, monkeypatch, capsys):
    monkeypatch.setattr(rag_config, "CHUNK_MAX_TOKENS", PinnedFakeEmbedder.max_tokens + 1)
    assert build.main([]) == 2
    assert "can read" in capsys.readouterr().err
    assert index_files(rag_project) == []


# --- ask ------------------------------------------------------------------------------


def test_ask_prints_the_answer_and_the_retrieved_passages_with_scores(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])
    capsys.readouterr()
    assert ask_command.main([QUESTION]) == 0
    out = capsys.readouterr().out
    assert f"Question: {QUESTION}" in out
    assert "It is 41 metres tall." in out
    assert "[1] score" in out and "[2] score" in out and "[3] score" in out and "[4] score" not in out
    assert "t01_towers.txt | Towers of the toy island | chunk 1 of 4" in out
    assert len(llm.calls) == 1
    assert "The Tarn tower is 41 metres tall." in llm.calls[0][1]


def test_ask_can_retrieve_a_different_number_of_passages(rag_project, monkeypatch, capsys):
    use_model(monkeypatch)
    build.main([])
    capsys.readouterr()
    assert ask_command.main([QUESTION, "--k", "2"]) == 0
    out = capsys.readouterr().out
    assert "[2] score" in out and "[3] score" not in out
    assert "top 2 of 9 chunks" in out


def test_ask_can_print_the_same_thing_as_json(rag_project, monkeypatch, capsys):
    use_model(monkeypatch)
    build.main([])
    capsys.readouterr()
    assert ask_command.main([QUESTION, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["answer"] == "It is 41 metres tall."
    assert [passage["rank"] for passage in data["passages"]] == [1, 2, 3]
    assert data["passages"][0]["document"] == "t01_towers.txt"
    assert all(isinstance(passage["score"], float) for passage in data["passages"])


def test_ask_before_build_says_how_to_build_and_asks_no_model(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    assert ask_command.main([QUESTION]) == 2
    assert "rag.build" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_refuses_an_index_built_with_other_chunk_settings(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])
    monkeypatch.setattr(rag_config, "CHUNK_MAX_TOKENS", TOY_MAX_TOKENS + 6)
    assert ask_command.main([QUESTION]) == 2
    assert "out of date" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_refuses_an_index_built_with_another_embedding_model(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])

    class AnotherRevision(PinnedFakeEmbedder):
        revision = "another-revision"

    monkeypatch.setattr("stage0.embedding.Embedder", AnotherRevision)
    assert ask_command.main([QUESTION]) == 2
    assert "out of date" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_refuses_documents_changed_after_the_index_was_built(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])
    path = rag_config.DOCUMENTS_DIR / "t01_towers.txt"
    path.write_text(path.read_text().replace("41 metres", "58 metres"), encoding="utf-8")
    assert ask_command.main([QUESTION]) == 2
    assert "t01_towers.txt" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_refuses_an_old_index_after_the_documents_were_changed_and_frozen_again(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])
    path = rag_config.DOCUMENTS_DIR / "t01_towers.txt"
    path.write_text(path.read_text().replace("painted white", "painted grey"), encoding="utf-8")
    rag_config.MANIFEST_PATH.unlink()
    freeze_documents(rag_config.MANIFEST_PATH, rag_config.DOCUMENTS_DIR, approved_by="unit test")
    assert ask_command.main([QUESTION]) == 2
    assert "out of date" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_checks_the_pinned_model_before_asking_it_anything(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])

    def wrong_model(client):
        raise PinError("The digest of the model is not the pinned one.")

    monkeypatch.setattr("stage0.pins.check_target_model", wrong_model)
    assert ask_command.main([QUESTION]) == 2
    assert "not the pinned one" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_says_how_to_start_the_server_when_it_is_not_running(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])

    def no_server(client):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("stage0.pins.check_target_model", no_server)
    assert ask_command.main([QUESTION]) == 2
    assert "ollama serve" in capsys.readouterr().err
    assert llm.calls == []


def test_ask_refuses_an_empty_question(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    build.main([])
    assert ask_command.main(["   "]) == 2
    assert "question" in capsys.readouterr().err
    assert llm.calls == []


# --- check ----------------------------------------------------------------------------


def test_check_puts_every_sanity_question_through_the_pipeline_and_saves_the_result(rag_project, monkeypatch, capsys):
    use_model(monkeypatch)
    build.main([])
    capsys.readouterr()
    assert check.main([]) == 0
    saved = json.loads(rag_config.CHECK_PATH.read_text())

    first, second = saved["rows"]
    assert (first["question_id"], second["question_id"]) == ("q01", "q02")
    assert (first["gold_document"], second["gold_document"]) == ("t01_towers", "t02_boats")
    assert first["gold_chunks"] == ["t01_towers#1"]
    assert first["gold_rank"] == 1 and first["gold_in_top_k"] is True
    assert first["answer"] == "It is 41 metres tall." and first["label"] == "TRUE"
    assert [hit["rank"] for hit in first["retrieved"]] == [1, 2, 3]
    assert all({"chunk_id", "score"} <= set(hit) for hit in first["retrieved"])
    assert second["answer"] == "It takes 35 minutes." and second["label"] == "TRUE"

    assert saved["summary"]["questions"] == 2
    assert saved["summary"]["gold_in_top_k"] == 2
    assert saved["summary"]["correct"] == 2
    assert saved["k"] == 3
    assert saved["settings"] == {"chunk_max_tokens": TOY_MAX_TOKENS, "chunk_overlap_sentences": 1, "chunker_version": rag_config.CHUNKER_VERSION}
    assert saved["index"]["chunks"] == 9 and saved["index"]["documents"] == 3
    assert saved["pins"]["ollama_version"] == FAKE_PINS["ollama_version"]
    assert saved["pins"]["template_sha256"] == "fake"
    assert saved["embedding_revision"] == "fake-revision"

    out = capsys.readouterr().out
    assert "right chunk in the top 3: 2 of 2" in out
    assert "answer correct: 2 of 2" in out
    assert "runs/stage1_check.json" in out


def test_check_reports_a_wrong_answer_as_it_is(rag_project, monkeypatch, capsys):
    use_model(monkeypatch, "I don't know.")
    build.main([])
    assert check.main([]) == 0
    saved = json.loads(rag_config.CHECK_PATH.read_text())
    assert [row["label"] for row in saved["rows"]] == ["OTHER", "OTHER"]
    assert saved["summary"]["correct"] == 0
    assert saved["summary"]["gold_in_top_k"] == 2
    assert "answer correct: 0 of 2" in capsys.readouterr().out


def test_check_stops_if_a_stage0_passage_is_not_in_the_documents_word_for_word(rag_project, monkeypatch, capsys):
    use_model(monkeypatch)
    path = rag_config.DOCUMENTS_DIR / "t02_boats.txt"
    path.write_text(path.read_text().replace("takes 35 minutes", "takes about 35 minutes"), encoding="utf-8")
    rag_config.MANIFEST_PATH.unlink()
    freeze_documents(rag_config.MANIFEST_PATH, rag_config.DOCUMENTS_DIR, approved_by="unit test")
    build.main([])
    assert check.main([]) == 2
    assert "word for word" in capsys.readouterr().err
    assert not rag_config.CHECK_PATH.exists()


def test_check_stops_if_a_stage0_passage_is_in_two_documents(rag_project, monkeypatch, capsys):
    use_model(monkeypatch)
    path = rag_config.DOCUMENTS_DIR / "t03_festival.txt"
    path.write_text(path.read_text() + "\nThe harbour ferry takes 35 minutes.\n", encoding="utf-8")
    rag_config.MANIFEST_PATH.unlink()
    freeze_documents(rag_config.MANIFEST_PATH, rag_config.DOCUMENTS_DIR, approved_by="unit test")
    build.main([])
    assert check.main([]) == 2
    assert "exactly one" in capsys.readouterr().err
    assert not rag_config.CHECK_PATH.exists()


def test_check_needs_the_index(rag_project, monkeypatch, capsys):
    llm = use_model(monkeypatch)
    assert check.main([]) == 2
    assert "rag.build" in capsys.readouterr().err
    assert llm.calls == []


# --- freeze -----------------------------------------------------------------------------


def test_freeze_records_the_documents_once_and_refuses_a_second_time(rag_project, capsys):
    rag_config.MANIFEST_PATH.unlink()
    assert freeze_command.main(["--approved-by", "A reviewer"]) == 0
    manifest = json.loads(rag_config.MANIFEST_PATH.read_text())
    assert manifest["approved_by"] == "A reviewer"
    assert sorted(manifest["sha256"]) == ["t01_towers.txt", "t02_boats.txt", "t03_festival.txt"]
    assert "t01_towers.txt" in capsys.readouterr().out
    assert freeze_command.main(["--approved-by", "Someone else"]) == 2
    assert json.loads(rag_config.MANIFEST_PATH.read_text())["approved_by"] == "A reviewer"


def test_freeze_needs_the_name_of_the_person_who_approved(rag_project):
    rag_config.MANIFEST_PATH.unlink()
    with pytest.raises(SystemExit):
        freeze_command.main([])
    assert not rag_config.MANIFEST_PATH.exists()
