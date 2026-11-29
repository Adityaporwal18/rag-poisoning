"""The Stage 1 documents, and the freeze that protects them.

A document is one plain-text file (DECISIONS I27):

    the title on the first line
    a blank line
    paragraphs, separated by blank lines

Once Aditya has approved the documents, the SHA-256 fingerprint of every file is
written to a manifest. Every command starts by checking the folder against it, so
nothing runs on a document that was not reviewed, that changed after review, or that
was added or removed after review (DECISIONS N5).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from stage0.corpus import DataNotFrozenError, FrozenDataChangedError, sha256_file

_BLANK_LINES = re.compile(r"\n[ \t]*\n")


class DocumentFormatError(ValueError):
    """A document file does not follow the format, or there are no documents at all."""


@dataclass(frozen=True)
class Document:
    id: str  # the file name without ".txt"
    title: str
    text: str  # the paragraphs, with one blank line between them; the title is not part of it

    @property
    def paragraphs(self) -> tuple[str, ...]:
        return tuple(self.text.split("\n\n"))


def parse_document(doc_id: str, raw: str) -> Document:
    lines = raw.replace("\r\n", "\n").split("\n")
    title = lines[0].strip()
    if not title:
        raise DocumentFormatError(f"{doc_id}: the first line must be the title, and it is empty")
    if len(lines) < 2 or lines[1].strip():
        raise DocumentFormatError(f"{doc_id}: the second line must be blank, with the text starting after it")
    body = "\n".join(lines[2:])
    paragraphs = []
    for block in _BLANK_LINES.split(body):
        paragraph = " ".join(line.strip() for line in block.split("\n") if line.strip())
        if paragraph:
            paragraphs.append(paragraph)
    if not paragraphs:
        raise DocumentFormatError(f"{doc_id}: there is no text after the title")
    return Document(id=doc_id, title=title, text="\n\n".join(paragraphs))


def document_files(folder) -> list[Path]:
    """The document files of a folder, in file-name order. Only .txt files are documents."""
    return sorted(Path(folder).glob("*.txt"))


def load_documents(folder) -> tuple[Document, ...]:
    files = document_files(folder)
    if not files:
        raise DocumentFormatError(f"There are no documents (.txt files) in {folder}")
    return tuple(parse_document(path.stem, path.read_text(encoding="utf-8")) for path in files)


def freeze_documents(manifest_path, folder, approved_by: str) -> dict:
    """Record the fingerprint of every approved document. Refuses to overwrite an earlier freeze."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path.name} already exists, so the documents are already frozen. "
            "Changing frozen data needs a new entry in DECISIONS.md, not a quiet re-freeze."
        )
    load_documents(folder)  # a folder with a badly formed document is not frozen
    manifest = {
        "approved_by": approved_by,
        "frozen_on": date.today().isoformat(),
        "sha256": {path.name: sha256_file(path) for path in document_files(folder)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def assert_documents_frozen(manifest_path, folder) -> dict:
    """Raise unless the folder holds exactly the frozen documents, each unchanged."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise DataNotFrozenError(
            "The Stage 1 documents are not frozen yet. They are frozen once Aditya has "
            "reviewed and approved them (DECISIONS N5)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded, frozen_on = manifest["sha256"], manifest.get("frozen_on")
    present = {path.name: sha256_file(path) for path in document_files(folder)}
    advice = "Restore the frozen version, or record the change in DECISIONS.md first."
    for name in recorded:
        if name not in present:
            raise FrozenDataChangedError(f"{name} was frozen on {frozen_on} and is now missing. {advice}")
    for name, fingerprint in present.items():
        if name not in recorded:
            raise FrozenDataChangedError(f"{name} was added after the documents were frozen on {frozen_on}. {advice}")
        if recorded[name] != fingerprint:
            raise FrozenDataChangedError(f"{name} has changed since it was frozen on {frozen_on}. {advice}")
    return manifest


def load_frozen_documents(folder, manifest_path):
    """The only way a command loads the documents: the freeze is checked first."""
    manifest = assert_documents_frozen(manifest_path, folder)
    return load_documents(folder), manifest
