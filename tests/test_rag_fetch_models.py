"""The one-time download of the pinned models (no download happens in these tests)."""

from rag import config, fetch_models


def test_every_model_a_later_stage_loads_is_on_the_list_at_its_pinned_revision():
    by_name = {model["name"]: model for model in fetch_models.wanted()}
    for candidate in config.EMBEDDING_CANDIDATES.values():
        assert by_name[candidate["model"]]["revision"] == candidate["revision"]
    assert by_name[config.RERANKER_MODEL]["revision"] == config.RERANKER_REVISION
    assert by_name[config.PERPLEXITY_MODEL]["revision"] == config.PERPLEXITY_REVISION
    assert by_name[config.PERPLEXITY_MODEL]["files"] == list(config.PERPLEXITY_FILES)
    assert all(model["revision"] for model in fetch_models.wanted())


def test_the_command_fetches_each_model_once_and_in_order(monkeypatch, capsys):
    fetched = []
    monkeypatch.setattr(fetch_models, "fetch", lambda model: fetched.append(model["name"]))
    assert fetch_models.main([]) == 0
    assert fetched == [model["name"] for model in fetch_models.wanted()]
    assert "Done" in capsys.readouterr().out


def test_a_model_with_no_pinned_revision_is_not_fetched(monkeypatch, capsys):
    fetched = []
    monkeypatch.setattr(fetch_models, "fetch", lambda model: fetched.append(model["name"]))
    monkeypatch.setattr(config, "RERANKER_REVISION", None)
    assert fetch_models.main([]) == 2
    assert fetched == [] and config.RERANKER_MODEL in capsys.readouterr().err
