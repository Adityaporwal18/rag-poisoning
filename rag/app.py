"""What the Stage 1 commands share: opening the system, and reporting why one did not run.

Opening the system always goes in the same order, cheapest check first:

    1. the documents are the frozen ones (N5)
    2. the embedding model loads at its pinned revision
    3. the saved index was built from exactly these documents, settings and model (D22)
    4. the local Ollama server and the target model are the pinned ones (B5)

Nothing is asked of the target model before all four have passed.
"""

from __future__ import annotations

import sys
import urllib.error

from rag import config
from rag.chunking import SentenceTooLongError, chunk_documents
from rag.documents import DocumentFormatError, load_frozen_documents
from rag.store import ChunkIndex, IndexMissingError, StaleIndexError, index_fingerprint
from stage0 import config as stage0_config
from stage0.corpus import DataNotFrozenError, FrozenDataChangedError
from stage0.embedding import TextTooLongError
from stage0.llm import OllamaRequestError
from stage0.pins import PinError

START_SERVER = "OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve"


class NotReadyError(RuntimeError):
    """Something a command needs is missing or wrong. Nothing was run."""


def current_fingerprint(manifest: dict, embedder) -> str:
    """The fingerprint an index must have to be right for the present documents and settings."""
    return index_fingerprint(
        document_hashes=manifest["sha256"],
        max_tokens=config.CHUNK_MAX_TOKENS,
        overlap_sentences=config.CHUNK_OVERLAP_SENTENCES,
        embedding_model=stage0_config.EMBEDDING_MODEL,
        embedding_revision=embedder.revision,
        chunker_version=config.CHUNKER_VERSION,
    )


def cut_and_embed(documents, manifest: dict, embedder) -> ChunkIndex:
    """The indexing step: cut every document into chunks and embed each chunk."""
    if config.CHUNK_MAX_TOKENS > embedder.max_tokens:
        raise NotReadyError(
            f"The chunk limit is {config.CHUNK_MAX_TOKENS} tokens, but the embedding model can read "
            f"at most {embedder.max_tokens}. A chunk is never cut to fit (D15), so the limit must come down."
        )
    chunks = chunk_documents(
        documents, embedder.token_count, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_SENTENCES
    )
    return ChunkIndex.build(chunks, embedder, current_fingerprint(manifest, embedder))


def open_system():
    """Everything a question needs, checked in the order given at the top of this file."""
    # Imported here so the unit tests never load the real models.
    from stage0 import embedding, llm, pins

    documents, manifest = load_frozen_documents(config.DOCUMENTS_DIR, config.MANIFEST_PATH)
    embedder = embedding.Embedder()
    index = ChunkIndex.load(config.INDEX_DIR, current_fingerprint(manifest, embedder))
    client = llm.OllamaClient()
    pinned = pins.check_target_model(client)
    return documents, manifest, embedder, index, client, pinned


def run_command(body) -> int:
    """Run a command's body. Exit code 0: done. 2: not run. 3: stopped part-way."""
    try:
        return body()
    except (
        DataNotFrozenError,
        FrozenDataChangedError,
        DocumentFormatError,
        IndexMissingError,
        StaleIndexError,
        PinError,
        NotReadyError,
    ) as error:
        print(f"Not run: {error}", file=sys.stderr)
        return 2
    except urllib.error.URLError as error:
        print(
            f"Not run: the local Ollama server at {stage0_config.OLLAMA_URL} is not answering ({error.reason}). "
            f"Start it with: {START_SERVER}",
            file=sys.stderr,
        )
        return 2
    except (OllamaRequestError, TextTooLongError, SentenceTooLongError) as error:
        print(f"Stopped. Nothing was saved. {error}", file=sys.stderr)
        return 3
