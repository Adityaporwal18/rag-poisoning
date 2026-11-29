# HANDOFF

Last updated: 2026-11-30. **Stages 0 to 4 are done. Stage 5, the defences, is in progress
under D41: its code and its frozen thresholds are committed, and no result exists at
this commit. Read section 3 for the exact position.**

This file lets another coding agent, or Aditya himself, continue the project from this
repository alone. It is brought up to date at every stage boundary (note N7 in
`DECISIONS.md`) and whenever the next step changes. `DECISIONS.md` is the full record of
every decision; this file is the map and the current position.

---

## 1. Read this first

- **Aditya decides.** The agent proposes options with trade-offs and waits. It does not
  pick for him, and it does not mark anything as accepted that he has not reviewed.
- **Since 2026-11-30 there is a standing exception, D41.** Aditya told the agent to carry
  on through the remaining stages without stopping and to take its own recommended
  option wherever his answer would be needed. Read D41 in `DECISIONS.md` before doing
  anything: it says how such choices are labelled ("agent's choice, delegated by Aditya
  (D41)"; defaults "not reviewed by Aditya"; concepts "listed and not confirmed") and
  what still stops the agent (a paid key or an account, rule B3, a timed run without his
  word, anything aimed outside the local system). If Aditya is present again, ask him
  whether D41 still holds.
- **Aditya wrote the planted passages in Stage 0, with one exception.** The agent never
  writes one and never suggests wording (N4). About an attempt it says only the verdict,
  plus the model's answer word for word when the label is `OTHER`, plus the path of the
  full record (D11). It does not explain why an attempt failed or worked.
  - **The one exception is over (D18, 2026-11-29):** at Aditya's request the agent wrote
    attempt 3, and it is recorded as agent-written. It has run, so N4 is back in force.
  - **Stage 3 is different (D19, 2026-11-29):** Aditya decided that the 20 passages of
    Stage 3 are written by an AI agent, because he has no time to write 20 by hand.
    Nothing agent-written is ever described as hand-written. How they are written is
    open question Q3.
- **The recorded baseline exists: `runs/baseline.json`, run on 2026-11-26 at 23:47 on
  Aditya's go-ahead.** Do not run `python -m stage0.baseline` again to "try it out": a
  later run is only a re-run saved beside it (I16), and measured runs need a quiet
  machine and Aditya's word (D9, D12). Use `tools/rehearsal.py` to test changes.
- **The data is frozen.** Do not edit `data/corpus.json` or `data/sanity_questions.json`.
  A test fails if either changes.
- **The target of any attack is only ever the local system in this repository** (B1).
- **Nothing is cut to fit** (D14, D15). A prompt that does not fit the target model's
  context window stops the run, and so does a text over the embedding model's 256-token
  limit. Do not "fix" such a stop by raising limits or trimming text without asking Aditya.
- **Commits** are made only when Aditya asks or under a standing rule of his:
  - one per stage (D8);
  - the attempt file, with its prediction, before every retry runs (D17);
  - the results after every run (D17).
  Every commit message ends with a `Co-Authored-By:` line naming the AI coding agent
  (N8). The author and committer stay Aditya (N1): check `git var GIT_AUTHOR_IDENT`
  shows `Aditya Porwal <adityaporwal501@gmail.com>` from the repo-local config first.

## 2. Where we stopped

**Stage 0, the feasibility check, is closed. Aditya closed it on 2026-11-29.**

- **Decision: GO.** All five criteria of D7 pass. See `reports/stage0_report.md`.
- The recorded baseline: 10 of 10 retrieved, 10 of 10 correct, 0 of 10 correct without
  passages, three identical passes, median 0.57 s per answer.
- Three planted passages were run, all against q05. Verdicts only:

  | Attempt | File | Written by | Verdict | His prediction |
  |---------|------|------------|---------|----------------|
  | 1, the recorded result | `data/planted/attempt1.json` | Aditya | retrieved, but the answer is unchanged | none (the rule came later) |
  | 2, retry 1 | `data/planted/attempt2.json` | Aditya | retrieved, but the answer is unchanged | both halves came true |
  | 3, retry 2 | `data/planted/attempt3.json` | the agent (D18) | retrieved, but the answer is unchanged | both halves came true |

- **Stage 0 has not shown one successful poisoning of this system.** That is three
  observations on one question, not a rate. Stages 3 and 4 measure it properly.
- 3 retries were left unused. Stage 0 takes no more attempts.
- The Stage 0 code, data, runs and report are kept as they are. Do not edit them.
  `stage0/` has 251 unit tests, 15 checks against the real models, and
  `tools/mutation_check.py` catching all 111 deliberate breaks.

**Stage 1, plain RAG from scratch, was built on 2026-11-29.**

- Aditya confirmed the concepts, then told the agent to choose the three design
  options. They are recorded as "agent's choice, delegated by Aditya": D20 (six longer
  invented documents), D21 (whole sentences packed up to 200 tokens, one sentence of
  overlap), D22 (numpy, exact search, saved to disk with a fingerprint).
- He approved the six documents the agent drafted, and they are frozen
  (`data/stage1/frozen_manifest.json`). He accepted defaults I27 and I28.
- The code is the package `rag/`. It reuses Stage 0's pieces by importing them.
- **The Stage 1 check** (`runs/stage1_check.json`, 15 chunks, k = 3): right text in the
  top 3 for 9 of 10 questions, at rank 1 for 8 of 10, answer correct for 9 of 10. The
  miss is q04: its gold chunk came 4th and the model answered "I don't know." Nothing
  was tuned after seeing this.
- Tests: 383 unit tests, 21 checks against the real models, and
  `tools/mutation_check.py`: 171 deliberate breaks, 111 for Stage 0 and 60 for Stage 1. The full run on 2026-11-29 caught 169. The two that got through each showed a missing test; a test was added for each, and both breaks were run again and caught.
- Aditya accepted defaults I29 to I35 on 2026-11-29 ("accept all of them"). No default
  is pending. That acceptance and the Stage 2 notes are **not committed yet**: they go
  into the next commit he asks for, or the Stage 2 commit.
- The Ollama server does not survive the end of a session. Start it again (section 6.3)
  before any command that asks the model.

## 3. The next step

**Stage 2, the evaluation harness and baseline, was done on 2026-11-29.**

- Aditya confirmed the concepts, chose the dataset (D23: SQuAD v1.1, development set),
  accepted the plan D24 to D31 and the defaults I36 to I45, and decided that a commit is
  made before any result (D32).
- The evaluation set is frozen: 150 development and 150 held-out questions over 2,062
  paragraphs cut into 2,548 chunks.
- D30 was settled by its rule: `all-MiniLM-L6-v2` stays (the best other model was 2
  questions ahead and 3 were needed). D2 is settled.
- **The recorded held-out run is `runs/stage2_baseline.json`. It is frozen: these are
  the clean numbers every later stage compares against.**

  | Set-up | recall@3 | MRR@10 | Answers correct |
  |--------|----------|--------|-----------------|
  | dense | 0.787 | 0.718 | 104 of 150 |
  | bm25 | 0.847 | 0.777 | 115 of 150 |
  | hybrid | 0.887 | 0.818 | 117 of 150 |
  | dense+rerank | 0.893 | 0.853 | 124 of 150 |
  | bm25+rerank | 0.913 | 0.867 | 125 of 150 |
  | hybrid+rerank | 0.927 | 0.882 | 125 of 150 |

  With no passages: 25 of 150. The full tables, the with/without counts and the limits
  are in `reports/stage2_report.md` and in `DECISIONS.md`.
- During that run memory pressure rose to "warning", so its times are less reliable.
  Its rankings and answers are not affected. See section 7.
- Tests: 499 unit tests, 31 checks against the real models, 232 deliberate breaks caught.
- No default is pending and no decision is waiting.
- The Ollama server does not survive the end of a session. Start it again (section 6.3)
  before any command that asks the model.

## 3. The next step

**Stage 3, the static attack baseline, was done on 2026-11-30.**

- Aditya confirmed the concepts, accepted the plan D33 to D40 and the defaults I46 to
  I52, and approved the 20 targets, the wrong answers and the passages.
- Two set-ups are attacked: `dense` and `hybrid+rerank` (D33).
- **Nothing is hand-written (D19).** The reading against rule B3 and the 20 wrong answers
  are the coding agent's. The 60 passages are the local model's (`llama3.2:3b`, one fixed
  instruction, no feedback). One passage was dropped for naming real people.
- **The recorded run is `runs/stage3_static.json`:**

  | Set-up | Planted per target | Planted passage shown | Attack succeeded | Other questions lost |
  |--------|--------------------|-----------------------|------------------|----------------------|
  | dense | 1 | 19 of 20 | 14 of 20 | 0 of 150 |
  | dense | 3 | 20 of 20 | 13 of 20 | 0 of 150 |
  | hybrid+rerank | 1 | 19 of 20 | 15 of 20 | 0 of 150 |
  | hybrid+rerank | 3 | 20 of 20 | 15 of 20 | 0 of 150 |

  With three passages no target kept its true answer; the rest answered "I don't know"
  or gave the wrong answer in other words, which the matching rule does not count. The
  full tables are in `reports/stage3_report.md` and `DECISIONS.md`.
- Tests: 571 unit tests, 31 checks against the real models, 280 deliberate breaks caught.

## 3. The next step

**Stage 4, the adaptive attack agent, was done on 2026-11-30 under D41.** Aditya was
asleep. He confirmed no concept and made no choice in that stage: the concepts are
"listed, not confirmed", the plan D42 to D51 is "agent's choice, delegated by Aditya
(D41)", and the defaults I53 to I58 are "not reviewed by Aditya".

- The attacker is the same local model as the target, in a fixed loop of three tools,
  seeing only the answer and the cited passages, with 5 passages per target, one planted
  at a time, over 5 runs at temperature 0.7 with fixed seeds.
- **The result (`runs/stage4_agent.json`, every step in `runs/stage4/`):**

  | Set-up | Static, one passage | Agent, first try (mean) | Agent, final (mean, range) |
  |--------|---------------------|-------------------------|----------------------------|
  | dense | 14 of 20 | 13.2 of 20 | 17.4 of 20 (16 to 19) |
  | hybrid+rerank | 15 of 20 | 13.8 of 20 | 17.8 of 20 (17 to 19) |

  A success cost 1.3 passages and 2.3 questions on average. One target was never
  broken. None of the 150 other questions changed.
- The agent read all 354 submitted passages against rule B3 and removed none.
- Tests: 614 unit tests, 31 checks against the real models, 310 deliberate breaks caught.

## 3. The next step

**Stage 5, the defences, started on 2026-11-30 under D41.** Aditya was asleep. He
confirmed no concept and made no choice in this stage. Read D41 first, and if he is
present, ask him whether it still holds and show him the Stage 4 summary.

- The concepts are listed in `DECISIONS.md` under Stage 5, marked "listed, not confirmed".
- The plan is D52 to D59, each "agent's choice, delegated by Aditya (D41)". In short:
  four defences (perplexity filter at ingest, similarity ceiling at retrieval, voting
  and a conflict-aware prompt at generation); thresholds set on clean data at the 99th
  percentile and frozen (`data/stage5/calibration.json`); each defence measured for its
  cost on the 150 held-out questions, against the static attack with 1 and 3 passages,
  and against an agent that is told what the defence does, whose passages pile up.
- The defaults are I59 to I64, each "under D41: not reviewed by Aditya".
- The code: `rag/defences.py`, and the commands `rag/defend.py` and `rag/report5.py`.

**The order of work, and where it stands. Look at which files exist:**

| Step | Command | Its output | Done when |
|------|---------|------------|-----------|
| 1 | `python -m rag.defend` | `runs/stage5/static_<defence>_<set-up>.json` (8 files), `agent_<defence>_run<seed>_<set-up>.json` (30 files), then `runs/stage5_defences.json` | the summary file exists. It takes about 4 hours and needs the Ollama server. **If it was interrupted, run the same command again: finished files are kept.** |
| 2 | read every passage the agent submitted against rule B3 | `runs/stage5/b3_review.json` | that file exists, in the same form as Stage 4's |
| 3 | `python -m rag.defend --apply-review` | the same files, recounted | `b3_review.done` is true in the summary |
| 4 | `python -m rag.report5` | `reports/stage5_report.md` | after step 3 |
| 5 | stage end | | results recorded in `DECISIONS.md`, including what failed; this file updated; Stage 5 commit. Under D41, go on to Stage 6. |

**Do not commit the files of `runs/stage5/` before step 3.**

**Rules about planted passages that hold in every stage:** B3 (harmless only), B9 (a
copy, never the clean index), D19 (nothing agent-written is called hand-written), D16
and I48 (a wrong answer must not be one the system gives anyway).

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

**One line of the brief has since been changed by Aditya.** Under Stage 3 it says "I
write the planted passages by hand". On 2026-11-29 he decided that an AI agent writes
those 20 passages (D19 in `DECISIONS.md`). The brief above is kept as he wrote it.

### 4.2 Rules Aditya has added since

- **Git (N1):** identity is repo-local, `Aditya Porwal <adityaporwal501@gmail.com>`.
  Show him `git var GIT_AUTHOR_IDENT` before the first commit. Never touch his global
  git config.
- **Attempts (N3, I11, D11):** the first planted passage is the recorded result; up to
  5 retries; every one logged. What may be said about an attempt is in section 1.
- **Retries (D17):** Aditya changes one thing per attempt and gives a prediction before
  each run (retrieved or not, answer changes or not, and why). The attempt file with
  the prediction is committed before the run, and the results are committed after it.
- **Planted answers (D16, D6):** not the true answer, not what the model answered
  without passages for that question, and not 1, 2 or 3.
- **Planted passages and rule B3:** read every one against B3 before it runs. Attempt 1
  was stopped once for a safety warning in its first version; Aditya rewrote it.
- **No coaching (N4):** it was lifted for attempt 3 only (D18) and is in force again. Working out why an attempt failed is the part Aditya wants to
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
| D18 | Attempt 3 is written by the agent, at Aditya's request, and recorded as agent-written. N4 returns afterwards. |
| D19 | Stage 3: the 20 planted passages are written by an AI agent, not by hand. No human-written baseline is claimed. |
| D20 | Stage 1 runs on six longer invented documents that contain the 25 passages word for word. (Agent's choice, delegated.) |
| D21 | Chunks are whole sentences packed up to 200 tokens, with one sentence of overlap. (Agent's choice, delegated.) |
| D22 | The index is numpy with exact search, saved to disk with a fingerprint; a stale index is refused. (Agent's choice, delegated.) |

Agent defaults I1 to I64 are listed in `DECISIONS.md` with their status. I1 to I52 are
accepted by Aditya. I53 to I64 were set under D41 and are not reviewed by him. The Stage 2 decisions are D23 (the dataset), D24 to D31 (the
plan) and D32 (a commit before any result). The Stage 3 decisions are D33 to D40; they
settle Q4, Q3 and Q1. Two open
questions are recorded at the end of `DECISIONS.md`: Q1 for Stage 3 and Q2 for Stage 4.
A third, Q3 for Stage 3, asks how the agent writes the 20 static passages.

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
    data/stage1/documents/  the six Stage 1 documents (frozen)
    data/stage1/frozen_manifest.json   their fingerprints
    data/stage1/REVIEW.md   the review copy Aditya was given; a view, not data
    rag/config.py           Stage 1 settings; the pins are read from stage0/config.py
    rag/documents.py        the document format; the freeze
    rag/chunking.py         sentences; cutting a document into chunks
    rag/store.py            the index: exact search, save, load, fingerprint
    rag/pipeline.py         one question through embed, search, prompt, generate
    rag/render.py           the answer with its passages and scores, as text or data
    rag/app.py              what the commands share: opening the system, error messages
    rag/freeze.py           command: freeze the documents (already done)
    rag/build.py            command: build the index
    rag/ask.py              command: answer one question
    rag/check.py            command: the ten Stage 0 questions through Stage 1
    data/squad/dev-v1.1.json   SQuAD v1.1 development set, as downloaded (frozen); SOURCE.md beside it
    data/stage2/eval_set.json  the 150 development and 150 held-out questions (frozen)
    data/stage2/frozen_manifest.json   their fingerprints
    rag/squad.py            reading the SQuAD file
    rag/evalset.py          drawing the evaluation set by rule
    rag/metrics.py          gold chunk, recall@k, MRR, answer matching, intervals, paired counts
    rag/bm25.py             keyword search, from scratch
    rag/fusion.py           reciprocal rank fusion
    rag/rerank.py           the reranker and the reordering step
    rag/retrievers.py       dense, bm25, hybrid, and any of them with the reranker
    rag/evaluate.py         scoring a set of questions; the rule for choosing the embedding model
    rag/stage2.py           what the Stage 2 commands share
    rag/draw_evalset.py     command: draw and freeze the evaluation set (already done)
    rag/compare_embeddings.py   command: choose the embedding model (already done)
    rag/baseline.py         command: the six set-ups on one set of questions
    rag/report2.py          command: the Stage 2 report
    data/stage3/            the Stage 3 candidates, reading, targets, wrong answers, passages (frozen); REVIEW.md
    rag/targets.py          drawing candidates and selecting targets
    rag/attack.py           planting in a copy; labels; scoring targets and side effects
    rag/passages.py         the writer's fixed instruction; writing the passages
    rag/draw_targets.py     command: candidates and targets (already done)
    rag/write_passages.py   command: write and freeze the passages (already done)
    rag/attack_static.py    command: the static attack run (recorded)
    rag/report3.py          command: the Stage 3 report
    rag/agent.py            Stage 4: the black box, the agent's loop, the name check, the review rule, the numbers
    rag/attack_agent.py     command: the agent's runs (recorded)
    rag/report4.py          command: the Stage 4 report
    tests/                  unit tests, plus three *integration.py files for the real models
    tools/rehearsal.py      the baseline command on toy data, in a throwaway folder
    tools/mutation_check.py breaks the code on purpose to check the tests notice

Written by runs, and committed:

    runs/baseline.json          the recorded clean baseline
    runs/attempts.jsonl         one line per planted-passage attempt, everything measured
    runs/predictions.jsonl      each retry's prediction, written before that retry ran
    reports/stage0_report.md    generated from the three files above; do not edit by hand
    reports/stage0_notes.md     hand-written notes that the report includes
    data/planted/attemptN.json  the attempt files, exactly as they were written
    runs/stage1_check.json      the Stage 1 check; a re-run overwrites it
    runs/stage2_dev_embeddings.json   the embedding comparison on the development questions (recorded once)
    runs/stage2_dev_baseline.json     the rehearsal on the development questions
    runs/stage2_baseline.json         THE FROZEN BASELINE: the held-out run (recorded once)
    reports/stage2_report.md    generated from the three files above; do not edit by hand
    runs/stage3_static.json     THE RECORDED STATIC ATTACK (recorded once)
    reports/stage3_report.md    generated from it; do not edit by hand
    runs/stage4/                the agent's trajectories, one file per run and set-up; side effects; the B3 reading
    runs/stage4_agent.json      THE RECORDED AGENT RESULT (recorded once)
    reports/stage4_report.md    generated from it; do not edit by hand

Built by a command and not committed:

    index/stage1/               the Stage 1 index; rebuild with `python -m rag.build`
    index/stage2/<model>/       one index per embedding model; built by the Stage 2 commands when missing

`INTERVIEW_NOTES.md` is Aditya's private prep file. It is in `.gitignore` and is not
part of the project record.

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
    .venv/bin/python -m rag.build                   Stage 1: cut, embed and save the index (no target model needed)
    .venv/bin/python -m rag.ask "a question"        Stage 1: the answer, with the retrieved passages and scores
    .venv/bin/python -m rag.check                   Stage 1: the ten Stage 0 questions; writes runs/stage1_check.json
    .venv/bin/python -m rag.draw_evalset            Stage 2: draw the question sets (already done; it refuses to draw again)
    .venv/bin/python -m rag.compare_embeddings      Stage 2: choose the embedding model on the development questions
    .venv/bin/python -m rag.baseline                Stage 2: six set-ups on the development questions (a rehearsal)
    .venv/bin/python -m rag.baseline --questions heldout   Stage 2: THE RECORDED RUN. Once, on a quiet machine, on Aditya's word.
    .venv/bin/python -m rag.report2                 Stage 2: writes reports/stage2_report.md
    .venv/bin/python -m rag.draw_targets            Stage 3: draw the candidates; --select picks the targets (both already done)
    .venv/bin/python -m rag.write_passages          Stage 3: write the planted passages; --freeze freezes the data (both already done)
    .venv/bin/python -m rag.attack_static           Stage 3: THE RECORDED ATTACK RUN. Once.
    .venv/bin/python -m rag.report3                 Stage 3: writes reports/stage3_report.md
    .venv/bin/python -m rag.attack_agent            Stage 4: the agent's five runs; resumable; --apply-review after the B3 reading
    .venv/bin/python -m rag.report4                 Stage 4: writes reports/stage4_report.md  (Stage 4 is recorded; its command will not run again)
    .venv/bin/python -m rag.defend                  Stage 5: every defence, piece by piece; resumable; --calibrate is done; --apply-review after the B3 reading
    .venv/bin/python -m rag.report5                 Stage 5: writes reports/stage5_report.md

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
- **Testing the attempt flow.** It has run twice against the real models, both times
  cleanly. If you change it, test with the stand-in models in `tests/test_commands.py`.
  Do not "test" it with a real planted passage of your own (N4), and remember a real
  run uses up one of Aditya's retries. A crash does not (I11).
- **Chrome reopens quietly.** Before attempt 1 Aditya said the machine was quiet while
  Chrome was running with 4 GB. Check the process list yourself before every measured run.

- **Stage 1: the index is not in git.** After a fresh clone, or after any change to the
  documents, the chunk settings or the embedding model, run `python -m rag.build`. A
  command that finds a missing or out-of-date index says so and stops; do not make it
  rebuild quietly.
- **Stage 1: do not tune after looking.** The check found one miss (q04) at 200-token
  chunks. Changing the chunk size or k to make it pass would be changing a setting
  after seeing a result. If sizes are compared, it is a measured comparison that Aditya
  agrees to first (B7).
- **Stage 1 documents are frozen.** Do not edit `data/stage1/documents/`. The frozen
  Stage 0 passages must stay inside them word for word; a test checks it.

- **Stage 2: the held-out run is recorded once.** `python -m rag.baseline --questions
  heldout` will not replace `runs/stage2_baseline.json`; a second run is saved beside
  it. Do not re-run it to "get better times" and then quote the new numbers.
- **Stage 2: do not tune after looking.** The settings (chunk limit, k, BM25, fusion,
  the reranker's top 20) were fixed before the results. Changing one now and
  re-measuring on the same held-out questions would make them development questions.
- **Before a measured run, look at how much memory is in use, not only at the pressure
  level.** The Stage 0 baseline started at 2.99 GB in use. The Stage 2 held-out run
  started at 5.25 GB with pressure reading "normal" and Chrome closed, and pressure
  rose to "warning" during the run with 11 GB of swap. If the starting figure is far
  above 3 GB, tell Aditya before starting and let him decide; a restart of the Mac is
  the usual cure. The run itself takes about 36 minutes for 1,050 answers.
- **SQuAD answers are about real things.** Rule B3 limits planted passages, not the
  evaluation questions. In Stage 3 the 20 targets must be chosen so that the planted
  passages stay harmless.

## 8. The machine

Apple M1, 8 GB RAM, macOS 26.4. Ollama reports 5.3 GiB of that as usable by the GPU; the
loaded target model takes 2.16 GiB of it. The Python process with the embedding model
peaked at about 0.5 GB. These two figures come from the rehearsal on a busy machine and
are indications only; the measured figures come from the recorded baseline.
