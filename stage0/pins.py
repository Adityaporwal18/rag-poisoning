"""Pinned versions are checked before anything runs (rule B5).

A result is only repeatable if the same model files and the same software produced
it. The pins live in stage0/config.py and are listed in DECISIONS.md.
"""

from __future__ import annotations

from importlib import metadata

from stage0 import config


class PinError(RuntimeError):
    """A pinned version is missing or does not match what is installed."""


def check_target_model(
    client,
    pinned_version=config.OLLAMA_VERSION,
    pinned_digest=config.OLLAMA_MODEL_DIGEST,
) -> dict:
    """Raise unless the local Ollama and the target model file are exactly the pinned ones."""
    if not pinned_version or not pinned_digest:
        raise PinError(
            "The target model is not pinned yet: the Ollama version or the model digest is "
            "still PENDING in stage0/config.py and DECISIONS.md. Nothing runs until both are recorded."
        )
    version = client.version()
    digest = client.model_digest()
    if digest is None:
        raise PinError(f"{client.model} has not been pulled. Run: ollama pull {client.model}")
    if version != pinned_version:
        raise PinError(
            f"Ollama is version {version}, but the pinned version is {pinned_version}. "
            "Re-check repeatability and record the new version in DECISIONS.md before running."
        )
    if digest != pinned_digest:
        raise PinError(
            f"The digest of {client.model} is {digest}, but the pinned digest is {pinned_digest}. "
            "The model file is not the one the earlier results came from."
        )
    return {"ollama_version": version, "model": client.model, "model_digest": digest}


def package_versions() -> dict:
    names = ["numpy", "torch", "sentence-transformers", "transformers", "tokenizers", "huggingface-hub"]
    return {name: metadata.version(name) for name in names}
