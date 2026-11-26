"""Rehearsal of the whole baseline command on the toy corpus from the tests, with the real models.

It runs stage0.baseline.main() itself, with every path pointed at a throwaway folder
outside the project, so the frozen data and the project's runs/ folder are never touched.
Its numbers are not results: the corpus is the five toy passages from tests/toy.py.

Run it after anything changes that the recorded baseline depends on (Ollama, the model,
the pins), so that a recorded run is never the first run against a changed setup.

Usage, from the project folder, with the Ollama server running:

    .venv/bin/python tools/rehearsal.py . /tmp/rag-rehearsal-work

The work folder must not exist yet, or must be empty.
"""

import json
import sys
from pathlib import Path

project = Path(sys.argv[1]).resolve()
work = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(project))

from stage0 import baseline, config, report  # noqa: E402
from stage0.corpus import freeze  # noqa: E402
from tests.toy import TOY_CORPUS, TOY_QUESTIONS  # noqa: E402

if work.exists() and any(work.iterdir()):
    sys.exit(f"{work} is not empty")
data = work / "data"
data.mkdir(parents=True)
corpus = data / "corpus.json"
questions = data / "sanity_questions.json"
manifest = data / "frozen_manifest.json"
corpus.write_text(json.dumps([{"id": p.id, "topic": p.topic, "text": p.text} for p in TOY_CORPUS], indent=2))
questions.write_text(
    json.dumps(
        [
            {"id": q.id, "question": q.question, "gold_passage_id": q.gold_passage_id, "gold_answers": list(q.gold_answers)}
            for q in TOY_QUESTIONS
        ],
        indent=2,
    )
)
freeze(manifest, [corpus, questions], approved_by="rehearsal on toy data")

config.ROOT = work
config.CORPUS_PATH = corpus
config.QUESTIONS_PATH = questions
config.MANIFEST_PATH = manifest
config.RUNS_DIR = work / "runs"
config.ATTEMPTS_LOG_PATH = work / "runs" / "attempts.jsonl"
config.REPORT_PATH = work / "reports" / "stage0_report.md"

# Safety: every path the command will read or write must be inside the throwaway folder.
for path in (config.CORPUS_PATH, config.QUESTIONS_PATH, config.MANIFEST_PATH, config.RUNS_DIR, config.REPORT_PATH):
    assert work in path.parents, path
    assert project not in path.parents, path

exit_code = baseline.main()
document = json.loads((config.RUNS_DIR / "baseline.json").read_text())
config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
config.REPORT_PATH.write_text(report.render(document, []))
print(f"\nrehearsal exit code: {exit_code}")
print(f"rehearsal report: {config.REPORT_PATH}")
