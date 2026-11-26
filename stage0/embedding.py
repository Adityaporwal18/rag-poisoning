"""The embedding model: turns a text into a vector of 384 numbers (DECISIONS D2).

The model files are downloaded once, at a pinned revision, by
stage0/fetch_embedding_model.py. After that they are always loaded from the local
cache with network access switched off (I3), and run on the CPU (I2).

A text is never cut to fit (D15). The model can read at most 256 tokens of a text.
Left alone it reads the first 256 and ignores the rest without a warning, so two long
texts that differ only after that point would get exactly the same vector. Here a
text over the limit stops the run instead.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from stage0 import config
from stage0.pins import PinError


class TextTooLongError(RuntimeError):
    """A text is longer than the embedding model can read. It is never cut to fit."""


def _load_model(model_name: str, revision: str, device: str):
    """Load the pinned model from the local cache only. Returns (model, revision loaded)."""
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
    return SentenceTransformer(folder, device=device, local_files_only=True), Path(folder).name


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
        self._model, self.revision = _load_model(model_name, revision, device)
        self.max_tokens = int(self._model.max_seq_length)  # the most the model reads of one text
        self.largest_text_tokens = 0  # the longest text embedded so far, for the run file

    def token_count(self, text: str) -> int:
        """How many tokens the model's own tokenizer makes of a text, its two marker tokens included."""
        encoded = self._model.tokenizer(
            str(text).strip(), add_special_tokens=True, truncation=False, verbose=False
        )
        return len(encoded["input_ids"])

    def embed(self, texts) -> np.ndarray:
        """One row of numbers per text. Stops the run if any text is over the limit (D15)."""
        texts = list(texts)
        counts = [self.token_count(text) for text in texts]
        for text, count in zip(texts, counts):
            if count > self.max_tokens:
                raise TextTooLongError(
                    f"A text of {count} tokens was given to the embedding model, which reads at most "
                    f"{self.max_tokens}. A text is never cut to fit, so nothing was embedded. "
                    f"The text begins: {text[:60]!r}"
                )
        self.largest_text_tokens = max([self.largest_text_tokens, *counts])

        vectors = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return np.asarray(vectors, dtype=np.float32)
