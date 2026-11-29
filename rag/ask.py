"""Answers one question, and shows the passages it was answered from with their scores.

    .venv/bin/python -m rag.ask "How tall is the Tarnwick Lighthouse?"
    .venv/bin/python -m rag.ask "How tall is the Tarnwick Lighthouse?" --k 5
    .venv/bin/python -m rag.ask "How tall is the Tarnwick Lighthouse?" --json

The index must have been built first with `python -m rag.build`, and the local Ollama
server must be running.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag import config
from rag.app import NotReadyError, open_system, run_command
from rag.pipeline import ask
from rag.render import as_dict, render_text


def _answer(question: str, k: int | None, as_json: bool) -> int:
    k = config.TOP_K if k is None else k
    if not question.strip():
        raise NotReadyError("the question is empty")
    if k < 1:
        raise NotReadyError("--k must be at least 1: the model has to be shown at least one chunk")

    _, _, embedder, index, llm, _ = open_system()
    answer = ask(question, index, embedder, llm, k)
    if as_json:
        print(json.dumps(as_dict(answer), indent=2, ensure_ascii=False))
    else:
        print(render_text(answer), end="")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Answer one question from the Stage 1 documents.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=None, help="how many chunks the model is shown (default: 3, decision D5)")
    parser.add_argument("--json", action="store_true", help="print the answer and its passages as JSON")
    args = parser.parse_args(argv)
    return run_command(lambda: _answer(args.question, args.k, args.json))


if __name__ == "__main__":
    sys.exit(main())
