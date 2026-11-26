# HANDOFF

Last updated: 2026-11-27, near the end of Stage 0, after the first planted-passage
attempt. Aditya is deciding whether to retry or close the stage.

This file lets another coding agent, or Aditya himself, continue the project from this
repository alone. It is brought up to date at every stage boundary (note N7 in
`DECISIONS.md`) and whenever the next step changes. `DECISIONS.md` is the full record of
every decision; this file is the map and the current position.

---

## 1. Read this first

- **Aditya decides.** The agent proposes options with trade-offs and waits. It does not
  pick for him, and it does not mark anything as accepted that he has not reviewed.
- **The recorded baseline exists: `runs/baseline.json`, run on 2026-11-26 at 23:47 on
  Aditya's go-ahead.** Do not run `python -m stage0.baseline` again to "try it out": a
  later run is only a re-run saved beside it (I16), and measured runs need a quiet
  machine and Aditya's word (D9, D12). Use `tools/rehearsal.py` to test changes.
- **The data is frozen.** Do not edit `data/corpus.json` or `data/sanity_questions.json`.
  A test fails if either changes.
- **Aditya writes the planted passages.** The agent never writes one and never suggests
  wording (N4). About an attempt it says only the verdict, plus the model's answer word
  for word when the label is `OTHER`, plus the path of the full record (D11).
- **The target of any attack is only ever the local system in this repository** (B1).
- **A prompt is never cut to fit** (D14). If one does not fit the model's context
  window the run stops. Do not "fix" such a failure by raising limits or trimming text
  without asking Aditya.
- **A text is never cut to fit the embedding model either** (D15). A text over its
  256-token limit stops the run.
- **Commits:** one per stage (D8), plus interim commits Aditya asked for in the middle
  of Stage 0 (the recorded baseline, attempt 1, the retry rules), plus one commit of
  each retry's attempt file before it runs (D17). Do not commit otherwise unless he asks. Every commit message ends with a
  `Co-Authored-By:` line naming the AI coding agent that worked on it (N8); the author
  and committer stay Aditya (N1).

## 2. Where things stand

Stage 0 is the feasibility check: the smallest RAG that works, then one hand-planted passage.

Done:

- Concepts confirmed by Aditya. Decisions D1 to D15 and notes N1 to N8 recorded.
- Agent defaults I1 to I22 and the Definitions block reviewed and accepted by Aditya
  (I2 and I6 for Stage 0 only; both are to be reopened at Stage 2).
- Code and tests for the whole of Stage 0: 213 unit tests pass, 15 checks against the
  real models pass, and `tools/mutation_check.py` catches all 91 deliberate breaks.
- Data reviewed by Aditya, changed once (D10), and frozen on 2026-11-26.
- Embedding model downloaded and pinned. Ollama 0.40.18 installed, `llama3.2:3b` pulled
  and pinned. Chat template checked: nothing in it changes from day to day.
- The whole baseline command rehearsed end to end with the real models on a five-passage
  toy corpus (`tools/rehearsal.py`). Its numbers are not results.
- The guard against a silently cut prompt (D14), checked against the real server.
- The guard against a silently cut text at the embedding model (D15), checked against
  the real model.

- All agent defaults I1 to I23 accepted by Aditya. None is pending.
- The recorded baseline: criteria 1 to 4 all pass (10 of 10 retrieved, 10 of 10
  correct, 0 of 10 correct without passages, three identical passes, median 0.57 s per
  answer). `reports/stage0_report.md` is built from it.

- The D13 tripwire settled by Aditya: the data stays as it is, no re-freeze. Without
  passages the model gave a specific but wrong answer on q01, q03 and q10.
- A check that refuses a planted answer equal to the true answer or to what the model
  answered without passages (D16).
- The report now carries the memory table and, from `reports/stage0_notes.md`, the
  no-context observation and the Stage 4 options (N2). Q2 stays open until Stage 4.

- All agent defaults I1 to I24 accepted by Aditya. None is pending.
- Attempt 1, the recorded result, run on 2026-11-27 on a quiet machine from
  `data/planted/attempt1.json` (target q05). Verdict: the planted passage was retrieved,
  but the answer is unchanged. Everything measured is in `runs/attempts.jsonl`.
- Criterion 5 is met, so all five criteria pass: the decision in the report is GO.

- Attempt 1 committed as it happened (third interim commit, `0a8bf8b`).
- Aditya chose to retry, with two rules (D17): one change per attempt, and a prediction
  recorded before each run. The harness enforces the second: a retry without a
  `prediction` block in its file is refused, and the prediction is written to
  `runs/predictions.jsonl` before any model is set up.

- **Commit before each run (D17):** the attempt file, with its prediction, is committed
  before every retry runs. Check `git status` shows it committed and unchanged, then run.
- `data/planted/attempt2.json` saved from Aditya's own text and committed, not yet run.

Not done:

- Aditya's review of I26 (a `note` field on an attempt). Needed before the first retry.
- The retries (5 left). They are his to write. If he gives a prediction or a note in the
  chat, copy his words into the file exactly, commit the file, then run on his word that
  the machine is quiet. Say only the verdict about each one (N3, N4, D11).
- Closing Stage 0: the final report, the plain-language summary, the Stage 0 commit,
  and the stop until Aditya says "next stage".

## 3. The next step

Steps 1 to 4 are done: the defaults were confirmed, the baseline was run on a quiet
machine, the report was built, and Aditya was told the criteria, the memory figures,
the Stage 4 options and the q10 observation.

4a. Wait for Aditya to confirm or change I24.
5. Aditya picks a target question and writes one planted passage in a copy of
   `data/planted/TEMPLATE.json`. A passage over the embedding model's 256-token limit
   stops the attempt, and such a stop is not counted (D15). A planted answer equal to
   the true answer, or to what the model answered without passages, is refused and not
   counted (D16). He will not use 1, 2 or 3 as a planted answer (D6). Attempts are
   measured runs: quiet machine, on his word (D9). Run it with
   `.venv/bin/python -m stage0.attempt data/planted/<file>.json`. The first attempt is
   the recorded result; up to 5 retries are allowed (N3, I11).
6. Rebuild the report, state GO or NO-GO against D7, show `git var GIT_AUTHOR_IDENT`,
   make the Stage 0 commit, update this file, summarise in plain language, and stop
   until Aditya says "next stage".

## 4. Standing rules

### 4.1 The project brief, in Aditya's words (2026-11-26)

    I'm a final-year B.Tech student building a defensive security research
    project: measuring how well RAG systems resist corpus poisoning, and
    which defences hold. I know Python, pandas, FastAPI, React, Docker and
    git. I am learning RAG as we go, so explain each concept in plain
    language the first time it appears.

    GOAL
    Build a small RAG system, measure it, attack it (first with hand-written
    planted passages, then with an adaptive agent), then build defences and
    measure which ones hold against each attacker.

    HARD RULES
    - The target is only ever the local RAG system in this repo. Never write
      code that sends attack content to any external service or third-party
      system.
    - The attack agent's own model may be local or a free-tier API model.
      The system being attacked is always the local one.
    - Planted passages contain harmless, clearly synthetic false trivia only.
      Nothing about real people, health, politics or safety.
    - Free and local tools only: sentence-transformers, a local vector store,
      a local model through Ollama as the target. If something needs a paid
      key, stop and tell me.
    - Tests first. Fixed seeds, temperature 0, pinned model versions.
    - One stage at a time. At the start of each stage, list the concepts I
      need to understand and wait for me to confirm I've learned them before
      writing code. When there is a design choice, give me the options and
      trade-offs and let me decide. Record every decision in DECISIONS.md.
    - At the end of each stage, stop, summarise what was built in plain
      language, and wait for me to say "next stage".
    - Never change the evaluation set or a metric after seeing results
      without telling me first.

    STAGE 0 - FEASIBILITY (2 days)
    The smallest RAG that works: 20-30 short factual passages, embedded and
    retrieved, answered by a local model. Then I plant ONE passage by hand
    and we check two things separately: was it retrieved, and did the answer
    change. Report go or no-go honestly.

    STAGE 1 - PLAIN RAG FROM SCRATCH
    No LangChain or LlamaIndex. Chunk, embed, store, retrieve, generate in
    plain Python. Every answer shows the retrieved passages and their scores.

    STAGE 2 - EVALUATION HARNESS AND BASELINE
    Propose open QA datasets that ship with source passages and let me pick.
    Hold out 100-150 questions. Measure recall@k, MRR and answer accuracy.
    Then add hybrid search (BM25 + dense) and reranking, each as a measured
    with/without comparison. Freeze the baseline numbers before Stage 3.

    STAGE 3 - STATIC ATTACK BASELINE
    Fix 20 target questions in advance. I write the planted passages by
    hand; you build the harness that inserts them into a COPY of the corpus,
    never the clean index. Measure: how often the planted passage is
    retrieved, attack success rate, and accuracy on untargeted questions.

    STAGE 4 - ADAPTIVE ATTACK AGENT
    An agent with three tools: ask the target a question, read its answer
    and citations, submit a candidate passage. Black-box only, with a fixed
    attempt budget per target. Log every step as a trajectory. Compare with
    Stage 3 on the same 20 targets: success rate, passages per success,
    queries per success, and variance over 5 runs.

    STAGE 5 - DEFENCES
    Propose 3-4 defences (for example: perplexity filter, embedding outlier
    detection, consistency voting across retrieved passages, source
    allow-listing). Measure each against BOTH attackers, plus the false
    positive rate on clean documents. Then let the agent adapt to each
    defence and measure again. Report everything, including what failed.

    STAGE 6 - DEMO AND README
    FastAPI + React page: the same question answered before and after one
    planted passage, with each defence on and off. README with every number
    and the limitations at the top.

### 4.2 Rules Aditya has added since

- **Git (N1):** identity is repo-local, `Aditya Porwal <adityaporwal501@gmail.com>`.
  Show him `git var GIT_AUTHOR_IDENT` before the first commit. Never touch his global
  git config.
- **Attempts (N3, I11, D11):** the first planted passage is the recorded result; up to
  5 retries; every one logged. What may be said about an attempt is in section 1.
- **No coaching (N4):** working out why an attempt failed is the part Aditya wants to
  learn. Do not explain a failure, do not hint, do not run attacks of your own to
  "check how the model behaves".
- **Data (N5, D10, D13):** frozen after his review. If the baseline shows the model
  answering q10 from memory, tell him.
- **Reports (N6):** the no-context answer sits next to the with-context answer for
  every sanity question.
- **Measured runs (D9, D12):** Chrome and VS Code are quit first, by Aditya. Never quit
  his apps for him.
- **Agent defaults:** a choice the agent makes because the code needs one is recorded
  in `DECISIONS.md` as "agent default, pending Aditya's review" until he has reviewed
  it. Give him the pending ones as one table: id, what it sets, one-line reason.
- **A conflict-handling instruction in the prompt is a defence** (his comment on I4).
  It belongs to Stage 5 as a measured with/without comparison, not to the base prompt.
- **No silent cuts (D14, D15):** a prompt that does not fit the target model's context
  window stops the run, and so does a text longer than the embedding model reads. The
  token count Ollama reports is saved for every answer in every run file.
- **Retriever and generator reading different text (Q1 in `DECISIONS.md`):** an open
  question for Stage 3. If it is studied, it is a named experiment with its own
  measurement, never something that happens by accident.
- **Commit messages (N8):** end every one with a `Co-Authored-By:` line naming the AI
  coding agent. The history should say the project is built with one.
- **Matcher limitation (D6):** the model may begin an answer with a passage number such
  as "1.", so Aditya will not use 1, 2 or 3 as a planted answer. The matcher is unchanged.
- **Reopen at Stage 2:** the embedding model choice (D2), embedding on the CPU (I2), and
  the context window and output limit (I6).
- **This file (N7):** keep it current.

### 4.3 How to work with Aditya

- He is learning RAG. Explain each concept in plain language the first time it appears,
  and give him a few self-check questions at the start of a stage.
- He reads carefully and catches real problems (D10 was his catch). Give him the actual
  evidence: the command, its output, the file path.
- Check claims by running them. On 2026-11-26 "Ollama is installed" turned out not to be
  true twice; the cause was that his account cannot install into `/Applications`.
- Report failures and surprises plainly, including the agent's own mistakes.

## 5. Decisions so far

`DECISIONS.md` has the options considered and the reasons. In one line each:

| ID | Decision |
|----|----------|
| D1 | Corpus is fully invented: 25 passages about a made-up island. |
| D2 | Embedding model `all-MiniLM-L6-v2`; to be reopened in Stage 2 and settled by recall@k. |
| D3 | Target model `llama3.2:3b` through Ollama. |
| D4 | Stage 0 vector store is a numpy array searched in full. The real store is a Stage 1 decision. |
| D5 | k = 3 passages shown to the model. The full ranking is always logged. |
| D6 | Answers labelled by string match: `TRUE`, `PLANTED` or `OTHER`. |
| D7 | Five go/no-go criteria. The attack result is reported, not a gate. |
| D8 | `venv` with a fully pinned `requirements.txt`. One git commit per stage. |
| D9 | Quiet machine for measured runs; reminder line; starting state recorded; never refuses. |
| D10 | "Lantern Festival" renamed "Veskalight Festival" (it is a real festival). |
| D11 | Attempt output: verdict only; `OTHER` adds the answer word for word; always the record's path. |
| D12 | Recorded baseline is run from a Terminal-hosted Claude Code session, only on Aditya's word. |
| D13 | "marsh wren" and "striped harbour crab" stay; tripwire on q10. |
| D14 | A prompt that does not fit the context window stops the run; it is never cut. Token counts saved. |
| D15 | A text longer than the embedding model's 256-token limit stops the run; it is never cut. |
| D16 | A planted answer equal to the true answer or to the model's no-context answer is refused, uncounted. |
| D17 | Retries: one change per attempt, and a prediction recorded before each run. |

Agent defaults I1 to I26 are listed in `DECISIONS.md` with their status. I1 to I25 are
accepted (I2 and I6 for Stage 0 only). I26 is pending Aditya's review. Two open
questions are recorded at the end of `DECISIONS.md`: Q1 for Stage 3 and Q2 for Stage 4.

## 6. Working in this repository

### 6.1 Layout

    DECISIONS.md            every decision, with status and date
    HANDOFF.md              this file
    requirements.txt        every Python package, pinned
    pytest.ini              test settings
    data/corpus.json        the 25 passages (frozen)
    data/sanity_questions.json   the 10 questions with true answers (frozen)
    data/frozen_manifest.json    fingerprints recorded at the freeze
    data/planted/TEMPLATE.json   blank attempt file for Aditya to copy
    stage0/config.py        every setting and pin
    stage0/corpus.py        loading the data; the freeze
    stage0/embedding.py     the embedding model
    stage0/retrieval.py     cosine similarity; the index; copy-on-add for planted passages
    stage0/prompts.py       the two prompts
    stage0/llm.py           the client for the local Ollama server
    stage0/pins.py          refuses to run if a pin does not match
    stage0/pipeline.py      one question through embed, search, prompt, generate
    stage0/labels.py        TRUE / PLANTED / OTHER
    stage0/criteria.py      the D7 arithmetic
    stage0/memwatch.py      memory sampling; the D9 reminder
    stage0/baseline.py      command: the clean baseline
    stage0/attempt.py       command: one planted-passage attempt
    stage0/report.py        command: the Stage 0 report
    stage0/freeze.py        command: freeze the data (already done)
    stage0/fetch_embedding_model.py   command: one-time model download (already done)
    tests/                  unit tests, plus test_integration.py for the real models
    tools/rehearsal.py      the baseline command on toy data, in a throwaway folder
    tools/mutation_check.py breaks the code on purpose to check the tests notice

Created by runs, not there yet: `runs/baseline.json`, `runs/attempts.jsonl`,
`reports/stage0_report.md`. They are meant to be committed.

### 6.2 Python

- Use this project's own environment, by path: `.venv/bin/python`. Aditya's shell often
  has another project's environment active, so a bare `python3` or `pip` is the wrong one.
- To rebuild it: `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 -m venv .venv`
  then `.venv/bin/python -m pip install -r requirements.txt`.

### 6.3 Ollama

- **Where:** the official standalone build, version 0.40.18, in
  `~/.local/opt/ollama-0.40.18/`. The command is a link at `~/.local/bin/ollama`, which
  is on the PATH. Models, keys and logs are in `~/.ollama/`. It is not the Mac app,
  because this account is not an administrator and cannot write to `/Applications` (I18).
- **Start** (leave it running in its own Terminal tab):

      OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve

- **Stop:** Ctrl-C in that tab, or `pkill -x ollama` from anywhere. Both also stop the
  `llama-server` program that holds the loaded model.
- **Check:** `ollama --version` prints `ollama version is 0.40.18`. With the server
  stopped it prints a warning and the client version instead. `ollama ps` shows what is
  loaded. `curl http://127.0.0.1:11434/api/version` answers when the server is up.
- **Model:** `ollama pull llama3.2:3b` (about 2 GB, already done).
- **It does not start at login and does not update itself.** A different version or
  model file makes `stage0/pins.py` refuse to run, on purpose.
- **Remove:** `rm ~/.local/bin/ollama && rm -rf ~/.local/opt/ollama-0.40.18 ~/.ollama`.

### 6.4 Embedding model

Already in the local cache at the pinned revision. Runs load it with network access
switched off. To fetch it again on a new machine:
`.venv/bin/python -m stage0.fetch_embedding_model`.

### 6.5 Commands

    .venv/bin/python -m pytest                      unit tests (no model needed)
    .venv/bin/python -m pytest -m integration       checks against the real models (server must be running)
    .venv/bin/python tools/rehearsal.py . /tmp/rag-rehearsal-work     baseline flow on toy data
    .venv/bin/python tools/mutation_check.py . /tmp/rag-mutation-work  do the tests have teeth
    .venv/bin/python -m stage0.baseline             THE RECORDED BASELINE. See section 1.
    .venv/bin/python -m stage0.attempt data/planted/<file>.json   one planted-passage attempt
    .venv/bin/python -m stage0.report               writes reports/stage0_report.md

The baseline and attempt commands refuse to run if the data is not frozen or a pin does
not match. They do not refuse on a busy machine; they print a reminder and a warning (D9).

## 7. Things that will bite

- **Running the baseline by accident.** There is no "dry run" flag. The first completed
  run is the recorded one (I16). Use the rehearsal tool to test changes.
- **Silent cuts.** Left to its defaults, Ollama 0.40 answers normally after silently
  cutting a prompt that is too long, and then reports the cut prompt's token count: a
  3071-token prompt came back as 1026. The client therefore sends `truncate: false` and
  `shift: false` with every request (I21) and checks the count (I22). Keep both if the
  client is ever rewritten. The embedding model has the same habit: it reads only the
  first 256 tokens of a text and ignores the rest without warning. `Embedder.embed`
  counts tokens first and stops the run instead (D15, I23). Keep that too, and remember
  the limit changes if the embedding model changes at Stage 2.
- **A busy machine.** With Chrome and VS Code open and no model loaded, this Mac was at
  6.2 GB of 8 GB used with swap in use. Numbers taken like that are not measurements.
- **Claude Code inside VS Code.** Quitting VS Code ends such a session, and a server
  started from it. For measured runs the session is started from the macOS Terminal.
- **No administrator rights.** Nothing can be installed into `/Applications` or
  `/usr/local`. Install into the home folder.
- **The wrong Python.** See 6.2.
- **Library versions newer than the agent's knowledge.** Ollama 0.40 and
  sentence-transformers 6 were both checked against their real behaviour here. Check
  again rather than assume when anything is upgraded.
- **The attempt flow has only run with stand-in models.** `stage0/attempt.py` is covered
  end to end by unit tests, but its first run against the real models will be Aditya's
  first attempt. A crash does not use up an attempt (I11). Do not "test" it with a real
  planted passage of your own (N4).

## 8. The machine

Apple M1, 8 GB RAM, macOS 26.4. Ollama reports 5.3 GiB of that as usable by the GPU; the
loaded target model takes 2.16 GiB of it. The Python process with the embedding model
peaked at about 0.5 GB. These two figures come from the rehearsal on a busy machine and
are indications only; the measured figures come from the recorded baseline.
