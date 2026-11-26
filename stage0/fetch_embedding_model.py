"""One-time download of the embedding model at its pinned revision.

This is the only Stage 0 command that uses the network, and it only downloads: no
project text is sent anywhere. After it has run, every other command loads the model
from the local cache with network access switched off (DECISIONS I3).

Run it with:

    .venv/bin/python -m stage0.fetch_embedding_model
"""

from __future__ import annotations

import sys

from stage0 import config


def main() -> int:
    if not config.EMBEDDING_REVISION:
        from huggingface_hub import model_info

        current = model_info(config.EMBEDDING_MODEL).sha
        print(f"EMBEDDING_REVISION is not pinned yet. The current revision of {config.EMBEDDING_MODEL} is:")
        print(f"  {current}")
        print("Record it in stage0/config.py and DECISIONS.md, then run this command again.")
        return 1

    from sentence_transformers import SentenceTransformer

    SentenceTransformer(
        config.EMBEDDING_MODEL, revision=config.EMBEDDING_REVISION, device=config.EMBEDDING_DEVICE
    )

    from stage0.embedding import Embedder

    embedder = Embedder()  # proves the pinned copy now loads from the local cache alone
    vector = embedder.embed(["A short neutral sentence."])[0]
    print(f"{config.EMBEDDING_MODEL} is cached at revision {embedder.revision}.")
    print(f"It turns a text into {vector.shape[0]} numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
