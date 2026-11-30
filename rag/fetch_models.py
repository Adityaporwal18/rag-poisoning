"""One-time download of the pinned models that Stages 2 and 5 use.

    .venv/bin/python -m rag.fetch_models

This and stage0/fetch_embedding_model.py are the only commands that use the network,
and they only download: no project text is sent anywhere. After they have run, every
other command loads its models from the local cache with network access switched off.

What is fetched, each at its pinned revision:
  - the embedding models that Stage 2 compared (D30)
  - the reranker (D29)
  - the small language model behind the perplexity filter (D52)
"""

from __future__ import annotations

import sys

from rag import config


def wanted() -> list[dict]:
    """Every model to fetch: its name, its pinned revision, and which files (None means all it needs)."""
    models = [
        {"name": candidate["model"], "revision": candidate["revision"], "files": None, "kind": "embedding"}
        for candidate in config.EMBEDDING_CANDIDATES.values()
    ]
    models.append({"name": config.RERANKER_MODEL, "revision": config.RERANKER_REVISION, "files": None, "kind": "reranker"})
    models.append(
        {"name": config.PERPLEXITY_MODEL, "revision": config.PERPLEXITY_REVISION, "files": list(config.PERPLEXITY_FILES), "kind": "perplexity"}
    )
    return models


def fetch(model: dict) -> None:
    if model["kind"] == "embedding":
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(model["name"], revision=model["revision"], device="cpu")
    elif model["kind"] == "reranker":
        from sentence_transformers import CrossEncoder

        CrossEncoder(model["name"], revision=model["revision"], device="cpu")
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model["name"], revision=model["revision"], allow_patterns=model["files"])


def main(argv=None) -> int:
    unpinned = [model["name"] for model in wanted() if not model["revision"]]
    if unpinned:
        print(f"Not fetched: no revision is pinned for {', '.join(unpinned)}.", file=sys.stderr)
        return 2
    for model in wanted():
        print(f"Fetching {model['name']} at revision {model['revision'][:12]} ...", flush=True)
        fetch(model)
    print("Done. Every pinned model is in the local cache.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
