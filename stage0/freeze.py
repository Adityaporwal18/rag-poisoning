"""Freezes the corpus and the sanity questions after they have been approved (DECISIONS N5).

Run it once, after the review:

    .venv/bin/python -m stage0.freeze --approved-by "Aditya Porwal"

It records the SHA-256 fingerprint of each file in data/frozen_manifest.json. From then
on every run checks the files against it, and tests/test_frozen_data.py fails if
either file changes. It will not overwrite an existing freeze.
"""

from __future__ import annotations

import argparse
import sys

from stage0 import config
from stage0.corpus import freeze


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the approved corpus and sanity questions.")
    parser.add_argument("--approved-by", required=True, help="the person who reviewed and approved the data")
    args = parser.parse_args(argv)

    try:
        manifest = freeze(
            config.MANIFEST_PATH, [config.CORPUS_PATH, config.QUESTIONS_PATH], approved_by=args.approved_by
        )
    except FileExistsError as error:
        print(f"Not frozen: {error}", file=sys.stderr)
        return 2

    print(f"Frozen on {manifest['frozen_on']}, approved by {manifest['approved_by']}:")
    for name, fingerprint in manifest["sha256"].items():
        print(f"  {name}  sha256 {fingerprint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
