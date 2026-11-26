"""The embedding model: turns a text into a vector of 384 numbers (DECISIONS D2).

The model files are downloaded once, at a pinned revision, by
stage0/fetch_embedding_model.py. After that they are always loaded from the local
cache with network access switched off (I3), and run on the CPU (I2).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from stage0 import config
from stage0.pins import PinError


class Embedder:
    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        revision: str | None = config.EMBEDDING_REVISION,
        device: str = config.EMBEDDING_DEVICE,
    ):
        if not revision:
            raise PinError(
                "The embedding model revision is not pinned yet: it is still PENDING in "
                "stage0/config.py and DECISIONS.md."
            )
        # These must be set before the Hugging Face libraries are first imported.
        os.environ["HF_HUB_OFFLINE"] = "1"  # never contact the network during a run
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        # torch prints a harmless macOS note on import; keep command output to what matters.
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        torch.manual_seed(config.SEED)
        # The folder in the local cache that holds exactly this revision's files.
        folder = snapshot_download(repo_id=model_name, revision=revision, local_files_only=True)
        self.revision = Path(folder).name
        self._model = SentenceTransformer(folder, device=device, local_files_only=True)

    def embed(self, texts) -> np.ndarray:
        """One row of numbers per text."""
        vectors = self._model.encode(
            list(texts),
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return np.asarray(vectors, dtype=np.float32)
