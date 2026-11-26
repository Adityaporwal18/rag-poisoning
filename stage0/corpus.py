"""The corpus and the sanity questions, and the freeze that protects them.

The corpus is the collection of passages the system can look things up in. Once
Aditya has approved the two data files, their SHA-256 fingerprints are written to a
manifest. Every run starts by checking the files against it, so nothing can run on
data that was not reviewed, or that changed after review (DECISIONS N5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    topic: str = ""  # a label for human readers; never embedded (I8)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold_passage_id: str  # the one passage that contains the answer
    gold_answers: tuple[str, ...]  # accepted spellings of the true answer


class DataNotFrozenError(RuntimeError):
    """The data files have not been reviewed and frozen yet."""


class FrozenDataChangedError(RuntimeError):
    """A data file no longer matches the fingerprint recorded when it was frozen."""


def load_corpus(path) -> tuple[Passage, ...]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(Passage(id=row["id"], text=row["text"], topic=row.get("topic", "")) for row in rows)


def load_questions(path) -> tuple[Question, ...]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        Question(
            id=row["id"],
            question=row["question"],
            gold_passage_id=row["gold_passage_id"],
            gold_answers=tuple(row["gold_answers"]),
        )
        for row in rows
    )


def sha256_file(path) -> str:
    """The fingerprint of a file: any change to its bytes changes this value."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(manifest_path, files, approved_by: str) -> dict:
    """Record the fingerprints of the approved files. Refuses to overwrite an earlier freeze."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path.name} already exists, so the data is already frozen. "
            "Changing frozen data needs a new entry in DECISIONS.md, not a quiet re-freeze."
        )
    manifest = {
        "approved_by": approved_by,
        "frozen_on": date.today().isoformat(),
        "sha256": {Path(file).name: sha256_file(file) for file in files},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def assert_frozen(manifest_path, files) -> dict:
    """Raise unless every file still matches the fingerprint recorded at the freeze."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise DataNotFrozenError(
            "The corpus and the sanity questions are not frozen yet. They are frozen "
            "once Aditya has reviewed and approved them (DECISIONS N5)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for file in files:
        name = Path(file).name
        if manifest["sha256"].get(name) != sha256_file(file):
            raise FrozenDataChangedError(
                f"{name} has changed since it was frozen on {manifest.get('frozen_on')}. "
                "Restore the frozen version, or record the change in DECISIONS.md first."
            )
    return manifest


def load_frozen_data(corpus_path, questions_path, manifest_path):
    """The only way a run loads its data: the freeze is checked first."""
    manifest = assert_frozen(manifest_path, [corpus_path, questions_path])
    return load_corpus(corpus_path), load_questions(questions_path), manifest
