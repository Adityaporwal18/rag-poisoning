"""Freezes the Stage 1 documents after they have been approved (DECISIONS N5).

Run it once, after the review:

    .venv/bin/python -m rag.freeze --approved-by "Aditya Porwal"

It records the SHA-256 fingerprint of every document in data/stage1/frozen_manifest.json.
From then on every command checks the folder against it, and tests/test_rag_frozen_data.py
fails if a document changes, is added or is removed. It will not overwrite an existing freeze.
"""

from __future__ import annotations

import argparse
import sys

from rag import config
from rag.documents import DocumentFormatError, freeze_documents


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the approved Stage 1 documents.")
    parser.add_argument("--approved-by", required=True, help="the person who reviewed and approved the documents")
    args = parser.parse_args(argv)

    try:
        manifest = freeze_documents(config.MANIFEST_PATH, config.DOCUMENTS_DIR, approved_by=args.approved_by)
    except (FileExistsError, DocumentFormatError) as error:
        print(f"Not frozen: {error}", file=sys.stderr)
        return 2

    print(f"Frozen on {manifest['frozen_on']}, approved by {manifest['approved_by']}:")
    for name, fingerprint in manifest["sha256"].items():
        print(f"  {name}  sha256 {fingerprint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
