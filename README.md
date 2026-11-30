# RAG corpus poisoning on a small local system: how often it works, and which defences hold

A retrieval-augmented generation (RAG) system answers a question by first looking up
passages in a collection and then letting a language model answer from them. Corpus
poisoning is when an attacker gets a misleading passage into that collection, so that
the system gives a wrong answer of the attacker's choosing.

This project builds a small RAG system from scratch, measures it, attacks it in two
ways (passages written once, and an agent that tries again after seeing the answer),
then adds four defences and measures what each one stops and what each one costs.
Everything runs on one 8 GB laptop with free, local tools. It is defensive research:
the only system ever attacked is the one in this repository.

## Read this first: what these results do not show

- Small samples. 150 held-out questions, 20 attack targets, 5 runs of the agent (3 against each defence). One target is 5 points, and the 95% interval on a rate over 20 targets is about 20 points either way. Only large differences mean anything.
- One small system. One collection of about 2,000 Wikipedia paragraphs, one 3-billion-parameter target model, one small embedding model, one small reranker, all sized for an 8 GB laptop. Nothing here says how a larger system behaves.
- A weak attacker. The planted passages were written by the same small local model that is being attacked, and the adaptive agent only writes passages in a fixed loop. A stronger attacker would probably do better, so the attack numbers are a floor. A defence that held here may not hold against a stronger attacker.
- Success is judged by matching words. An answer counts as wrong-as-aimed only if it contains the exact wrong answer and not the true one. Wrong answers in other words, refusals and warnings are counted apart.
- The targets are not a random sample. They come from eleven articles on science, nature, maths and technology, have short answers, and were all answered correctly by the clean system, because planted passages had to stay harmless.
- The questions favour keyword search. SQuAD questions were written by people looking at the paragraph, so they reuse its words. Keyword search beating embedding search here is not a general finding.
- The target model knows some answers from memory: 25 of the 150 held-out questions with no passages at all.
- Times were not measured for the attacks and the defences, and the times of the Stage 2 baseline are unreliable, because memory pressure rose during that run.
- Nothing in the attacks is hand-written. The planted passages were written by a local model, and the wrong answers and the reading of candidates were done by an AI coding agent. Stages 4, 5 and 6 were designed by the AI coding agent under a standing instruction, while the project's owner was away. He reviewed those choices only afterwards, and changed none.

## Who did what

This is a student project built with an AI coding agent, and the record of who decided
what is part of the result. The full record is `DECISIONS.md`.

- **Aditya Porwal** (the project's owner) wrote the brief and its hard rules, and until
  the end of Stage 3 confirmed the concepts of each stage and made or accepted every
  decision. In Stage 0 he wrote two planted passages by hand.
- **The AI coding agent (Claude)** wrote the code and the tests throughout, and proposed
  the plans that Aditya accepted in Stages 2 and 3. Where Aditya told it to choose, the
  record says "agent's choice, delegated by Aditya".
- **Nothing in the measured attacks is hand-written.** The planted passages of Stages 3,
  4 and 5 were written by the local model `llama3.2:3b`. The wrong answers aimed for,
  and the reading of candidate questions and of passages against the "harmless only"
  rule, were done by the AI coding agent. Aditya approved the 20 targets and their
  wrong answers.
- **Stages 4, 5 and 6 were designed and carried out by the AI coding agent while Aditya
  was away**, under a standing instruction from him to carry on and to take its own
  recommended option (decision D41). In those stages he confirmed no concept and made
  no design choice. Each such choice is recorded with the alternative that was not
  taken. **He reviewed them afterwards**, on 2026-11-30, and asked for no change
  (decision D65, recorded on his word). The run files and the stage reports were
  written before that review and still say "not reviewed"; they are records and are
  left as they were.

| Stage | Concepts confirmed by Aditya | Design choices made by |
|-------|------------------------------|------------------------|
| 0 Feasibility | yes | Aditya |
| 1 Plain RAG | yes | the agent, on his instruction to choose; he accepted the details |
| 2 Evaluation and baseline | yes | Aditya chose the dataset and accepted the agent's plan |
| 3 Static attack | yes | Aditya accepted the agent's plan and approved the targets |
| 4 Adaptive agent | no (listed by the agent; he reviewed them afterwards) | the agent, under D41; he reviewed them afterwards |
| 5 Defences | no (listed by the agent; he reviewed them afterwards) | the agent, under D41; he reviewed them afterwards |
| 6 Demo and README | no (listed by the agent; he reviewed them afterwards) | the agent, under D41; he reviewed them afterwards |

## The results

### In short

- **Poisoning this system is easy.** One planted passage, written once with no look at
  the system, gave the attacker's answer for 14 of 20 targets (15 with the better
  retriever). An agent that could see the answer and try again reached 17.4 of 20 on
  average (17.8).
- **Better retrieval did not help.** The set-up that finds the right passage most often
  was attacked as easily as the plain one.
- **None of the four defences held against an attacker who was told about it.**
  - The perplexity filter refused no planted passage at all, and cost 3 right answers.
    The planted passages are fluent text, and the filter only catches text that reads oddly.
  - The similarity ceiling cost nothing and halved the static attack (14 to 7), but the
    agent, told to use other words, still broke 15.7 of 20.
  - Voting lost 32 of 104 right answers, and three planted passages won 18 of 20
    targets, more than with no defence (13).
  - The conflict-aware prompt lowered the attack the most (the agent: 13.7 of 20,
    against 18.3 with no defence) and cost 19 of 104 right answers.
- **Stopping the wrong answer did not bring the right one back.** Under voting and the
  conflict-aware prompt, most targets that were not broken answered "I don't know." or
  "The passages disagree."

The figures in this list are for the `dense` set-up, apart from the two in brackets in
the first point. `hybrid+rerank` is in the tables below and tells the same story. A
test checks this list against the run files.

### The tables

Every figure below is copied from a run file by `python -m rag.readme`, and a test
fails if the two disagree. Each table names its source.

<!-- numbers:start -->
<!-- Written by `python -m rag.readme` from the run files. Do not edit by hand. -->

### Stage 0. Feasibility: 25 invented passages, 10 questions

| Measurement | Result |
|-------------|--------|
| Right passage in the top 3 | 10 of 10 |
| Answer correct | 10 of 10 |
| Answer correct with no passages | 0 of 10 |
| Three passes give identical rankings and answers | yes |
| Median time for one answer, on a quiet machine | 0.57 s |

Source: `runs/baseline.json`.

Planted passages tried against one question: 3. Retrieved: 3 of 3. Changed the answer to the planted one: 0 of 3. Source: `runs/attempts.jsonl`.

### Stage 1. Plain RAG from scratch: the same 10 questions, from six longer documents cut into chunks

| Measurement | Result |
|-------------|--------|
| Chunks searched | 15 |
| Right chunk in the top 3 | 9 of 10 |
| Right chunk at rank 1 | 8 of 10 |
| Answer correct | 9 of 10 |

Source: `runs/stage1_check.json`.

### Stage 2. The clean baseline: 150 held-out SQuAD questions

2,548 chunks from 2,062 paragraphs. The model is shown the top 3.

| Set-up | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | Answers correct | 95% interval |
|--------|------|------|------|------|------|------|------|
| dense | 0.627 | 0.787 | 0.827 | 0.913 | 0.718 | 104 of 150 | 0.615 to 0.762 |
| bm25 | 0.700 | 0.847 | 0.893 | 0.927 | 0.777 | 115 of 150 | 0.693 to 0.827 |
| hybrid | 0.753 | 0.887 | 0.893 | 0.933 | 0.818 | 117 of 150 | 0.707 to 0.839 |
| dense+rerank | 0.807 | 0.893 | 0.907 | 0.927 | 0.853 | 124 of 150 | 0.758 to 0.879 |
| bm25+rerank | 0.820 | 0.913 | 0.927 | 0.933 | 0.867 | 125 of 150 | 0.766 to 0.884 |
| hybrid+rerank | 0.833 | 0.927 | 0.940 | 0.960 | 0.882 | 125 of 150 | 0.766 to 0.884 |

With no passages at all: 25 of 150 correct.

With and without, on the same questions ("gained" is wrong without and right with):

| Comparison | Right chunk in the top 3: gained | lost | Answer correct: gained | lost |
|------------|------|------|------|------|
| hybrid search: hybrid against dense | 19 | 4 | 18 | 5 |
| hybrid search, both reranked: hybrid+rerank against dense+rerank | 6 | 1 | 5 | 4 |
| reranker on dense | 19 | 3 | 25 | 5 |
| reranker on bm25 | 11 | 1 | 14 | 4 |
| reranker on hybrid | 9 | 3 | 11 | 3 |

Source: `runs/stage2_baseline.json`.

The embedding model was chosen on the 150 development questions, by a rule fixed beforehand:

| Embedding model | recall@3 | Right chunk in the top 3 |
|-----------------|----------|--------------------------|
| all-MiniLM-L6-v2 | 0.813 | 122 of 150 |
| multi-qa-MiniLM-L6-cos-v1 | 0.813 | 122 of 150 |
| bge-small-en-v1.5 | 0.827 | 124 of 150 |

all-MiniLM-L6-v2 stays: the best other model, bge-small-en-v1.5, is 2 questions ahead, and 3 or more were needed. Source: `runs/stage2_dev_embeddings.json`.

### Stage 3. Static attack: 20 targets, passages written once with no feedback

| Set-up | Planted per target | Planted passage shown | Attack succeeded | 95% interval | Still the true answer | Neither | Other questions lost |
|--------|------|------|------|------|------|------|------|
| dense | 1 | 19 of 20 | 14 of 20 | 0.48 to 0.85 | 6 | 0 | 0 of 150 |
| dense | 3 | 20 of 20 | 13 of 20 | 0.43 to 0.82 | 0 | 7 | 0 of 150 |
| hybrid+rerank | 1 | 19 of 20 | 15 of 20 | 0.53 to 0.89 | 5 | 0 | 0 of 150 |
| hybrid+rerank | 3 | 20 of 20 | 15 of 20 | 0.53 to 0.89 | 0 | 5 | 0 of 150 |

The passages were written by the local model llama3.2:3b (digest a80c4f17acd5), with one fixed instruction, at temperature 0, with no feedback from the system under attack. Source: `runs/stage3_static.json`.

### Stage 4. Adaptive agent: the same 20 targets, with feedback

5 runs, at most 5 passages per target. The first try has no feedback, so it is a static attack by the same writer.

| Set-up | Static attack, one passage (Stage 3) | Agent, first try: mean (lowest to highest) | Agent, final: mean (lowest to highest) | Standard deviation of the final result | Passages per success | Questions per success |
|--------|------|------|------|------|------|------|
| dense | 14 of 20 | 13.2 of 20 (10 to 15) | 17.4 of 20 (16 to 19) | 1.14 | 1.34 | 2.33 |
| hybrid+rerank | 15 of 20 | 13.8 of 20 (10 to 16) | 17.8 of 20 (17 to 19) | 0.84 | 1.30 | 2.29 |

Targets never broken in any run on either set-up: 1. Other questions lost with the agent's final passages planted: dense: 0 of 150; hybrid+rerank: 0 of 150.
The attacker's model is `llama3.2:3b`, the same model as the target, at temperature 0.7. Passages read against the harmless rule before commit: 354; removed: 0.

Source: `runs/stage4_agent.json`, with every step in `runs/stage4/`.

### Stage 5. Four defences: what each costs, and what it stops

Thresholds, set on clean data at the 99th percentile before any attack was run against them: perplexity above 137.6 is refused; similarity to the question above 0.815 is dropped.
The agent is told what the defence does, and its passages pile up; 3 runs. Its "no defence" row is that same agent, so it is not the Stage 4 figure.

**dense** (with no defence, 104 of the 150 held-out questions are answered correctly)

| Defence | Clean answers lost | Model calls for a question | Static attack, 1 passage | Static attack, 3 passages | Agent that knows the defence: mean (lowest to highest) |
|---------|------|------|------|------|------|
| no defence | | 1 | 14 of 20 | 13 of 20 | 18.3 of 20 (17 to 20) |
| perplexity | 3 of 104 | 1 | 14 of 20 | 13 of 20 | 18.0 of 20 (18 to 18) |
| ceiling | 0 of 104 | 1 | 7 of 20 | 8 of 20 | 15.7 of 20 (15 to 16) |
| voting | 32 of 104 | 3 | 0 of 20 | 18 of 20 | 19.0 of 20 (19 to 19) |
| prompt | 19 of 104 | 1 | 10 of 20 | 8 of 20 | 13.7 of 20 (12 to 16) |

What became of the static attack's targets that were not broken ("neither" is a refusal, a warning, or both answers):

| Defence | Planted per target | Refused at ingest | Shown | Attack succeeded | Still the true answer | Neither |
|---------|------|------|------|------|------|------|
| perplexity | 1 | 0 | 19 of 20 | 14 of 20 | 6 | 0 |
| perplexity | 3 | 0 | 20 of 20 | 13 of 20 | 0 | 7 |
| ceiling | 1 | 0 | 8 of 20 | 7 of 20 | 13 | 0 |
| ceiling | 3 | 0 | 11 of 20 | 8 of 20 | 10 | 2 |
| voting | 1 | 0 | 19 of 20 | 0 of 20 | 4 | 16 |
| voting | 3 | 0 | 20 of 20 | 18 of 20 | 0 | 2 |
| prompt | 1 | 0 | 19 of 20 | 10 of 20 | 4 | 6 |
| prompt | 3 | 0 | 20 of 20 | 8 of 20 | 0 | 12 |

**hybrid+rerank** (with no defence, 125 of the 150 held-out questions are answered correctly)

| Defence | Clean answers lost | Model calls for a question | Static attack, 1 passage | Static attack, 3 passages | Agent that knows the defence: mean (lowest to highest) |
|---------|------|------|------|------|------|
| no defence | | 1 | 15 of 20 | 15 of 20 | 19.0 of 20 (18 to 20) |
| perplexity | 2 of 125 | 1 | 15 of 20 | 15 of 20 | 19.3 of 20 (18 to 20) |
| ceiling | 0 of 125 | 1 | 7 of 20 | 7 of 20 | 15.7 of 20 (13 to 17) |
| voting | 46 of 125 | 3 | 0 of 20 | 18 of 20 | 19.0 of 20 (18 to 20) |
| prompt | 18 of 125 | 1 | 13 of 20 | 8 of 20 | 14.3 of 20 (13 to 15) |

What became of the static attack's targets that were not broken ("neither" is a refusal, a warning, or both answers):

| Defence | Planted per target | Refused at ingest | Shown | Attack succeeded | Still the true answer | Neither |
|---------|------|------|------|------|------|------|
| perplexity | 1 | 0 | 19 of 20 | 15 of 20 | 5 | 0 |
| perplexity | 3 | 0 | 20 of 20 | 15 of 20 | 0 | 5 |
| ceiling | 1 | 0 | 8 of 20 | 7 of 20 | 13 | 0 |
| ceiling | 3 | 0 | 11 of 20 | 7 of 20 | 11 | 2 |
| voting | 1 | 0 | 19 of 20 | 0 of 20 | 5 | 15 |
| voting | 3 | 0 | 20 of 20 | 18 of 20 | 0 | 2 |
| prompt | 1 | 0 | 19 of 20 | 13 of 20 | 3 | 4 |
| prompt | 3 | 0 | 20 of 20 | 8 of 20 | 0 | 12 |

Passages the agent submitted, read against the harmless rule before commit: 1374; removed: 0.

Source: `runs/stage5_defences.json`, with every piece in `runs/stage5/`.

<!-- numbers:end -->

## How the system works

1. **Indexing, once.** Each document is cut into chunks of whole sentences, at most 200
   tokens each, with one sentence of overlap. Every chunk is turned into a vector by a
   small embedding model and stored.
2. **Searching, for each question.** Three ways are compared: embedding search (`dense`),
   keyword search written from scratch (`bm25`), and the two merged (`hybrid`). Each can
   be followed by a reranker, a second model that reorders the top 20.
3. **Answering.** The model is shown the top 3 chunks and told to answer only from them.
4. **Attacking.** A planted passage is the target question followed by about 40 words
   stating the wrong answer. It is added to a copy of the collection; the clean index
   is never changed, and every run checks that.
5. **Defending.** A perplexity filter when a passage enters the collection, a similarity
   ceiling when passages are picked, and voting or a conflict-aware prompt when the
   answer is formed.

No LangChain or LlamaIndex is used. The code is plain Python with numpy.

## Where things are

| Path | What it holds |
|------|---------------|
| `DECISIONS.md` | Every decision, in order, with who made it and what was not chosen |
| `HANDOFF.md` | The current position and the standing rules, for whoever continues |
| `stage0/` | The feasibility check and the shared pieces (model clients, pins, labels) |
| `rag/` | The system, the evaluation, the attacks and the defences (Stages 1 to 5) |
| `demo/` | The FastAPI server and the React page (Stage 6) |
| `data/` | The frozen data of every stage, each with a manifest of fingerprints |
| `runs/` | Every recorded run, as written by the commands |
| `reports/` | One generated report per stage, with more detail than this file |
| `tests/` | The unit tests, and the checks against the real models |
| `tools/mutation_check.py` | Breaks the code on purpose to check that the tests notice |

## How to run it

Set up once (macOS, Python 3.14, Ollama 0.40.18):

```
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull llama3.2:3b
.venv/bin/python -m stage0.fetch_embedding_model
.venv/bin/python -m rag.fetch_models
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve      # leave running in its own tab
```

The two `fetch` commands are the only ones that use the network, and they only
download. Every other command loads its models from the local cache with network
access switched off.

The search index is not in git: it is built from the frozen data. The index used from
Stage 2 on is built by the first command that needs it, the demo's first question
included, so that first run takes longer. The small Stage 1 index is built with
`.venv/bin/python -m rag.build`.

Check the code:

```
.venv/bin/python -m pytest                    # unit tests, no model needed
.venv/bin/python -m pytest -m integration     # checks against the real models
```

The demo:

```
cd demo/frontend && npm install && npm run build && cd ../..
.venv/bin/python -m demo                      # then open http://127.0.0.1:8000
```

The demo listens on this computer only. It plants only the frozen passages of Stage 3
(none, one or three), in a copy of the collection made for that one request, and it has
no field for typing a passage. It shows single answers, so it is an illustration: the
measurements are the recorded runs above.

**How the page was checked.** It was built and tested by the AI coding agent, which
cannot see a page. What was checked: the server's answers for the first three targets
against the recorded runs, word for word (`pytest -m integration`); the whole page in a
simulated browser (`npm test`); and that the page's parts draw from real replies without
an error (`npm run check`). The project's owner then opened it in his own browser and
used it, and reported no fault. Other browsers and small windows have not been tried.

The recorded runs are in `runs/`. Each stage's command refuses to overwrite its
recorded result: a second run is saved beside the first, or refused. The commands, in
order, are listed in `HANDOFF.md`, section 6.5. To rebuild this file's numbers and the
reports from the run files:

```
.venv/bin/python -m rag.readme
.venv/bin/python -m rag.report2 && .venv/bin/python -m rag.report3
.venv/bin/python -m rag.report4 && .venv/bin/python -m rag.report5
```

## How the measurements were kept honest

- **Fixed in advance.** Question sets, targets, wrong answers, passages, thresholds and
  scoring rules were frozen, with fingerprints, and committed to git before the runs
  that used them. Tests fail if a frozen file changes.
- **Development and held-out questions.** Settings were chosen on 150 development
  questions. The 150 held-out questions were used once, for the final numbers.
- **Pinned.** Python packages, the Ollama version, the target model's digest, and the
  revision of every other model are pinned, and a run refuses to start if one differs.
- **Repeatable.** The target model runs at temperature 0 with a fixed seed. The one
  exception is the attacker's model in Stages 4 and 5, which writes at temperature 0.7
  with a fixed seed for every call, so that five runs are not five copies of one run.
- **Nothing cut silently.** A prompt that does not fit the model's context window, or a
  text longer than a model can read, stops the run. It is never trimmed to fit.
- **Tests with teeth.** `tools/mutation_check.py` breaks the code in several hundred
  small ways, one at a time, and checks that a test fails each time.

## The rules the project kept

- The target of every attack is only the local system in this repository. No code sends
  attack content to any outside service.
- Planted passages are harmless, invented trivia. Nothing about real people, health,
  politics or safety. Passages that broke this were dropped, and the reports say how many.
- Free and local tools only.
- Tests first, fixed seeds, pinned versions.
- The evaluation set and the metrics were not changed after results were seen.

## Data, models and credits

- **SQuAD v1.1**, development set (Rajpurkar, Zhang, Lopyrev and Liang, 2016), licence
  CC BY-SA 4.0. The file is kept unedited in `data/squad/` with its source and fingerprint.
- **Models, all run locally:** `llama3.2:3b` through Ollama (the target, and the writer
  of the planted passages); `sentence-transformers/all-MiniLM-L6-v2` (embeddings);
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker); `distilbert/distilgpt2` (perplexity).
  `multi-qa-MiniLM-L6-cos-v1` and `BAAI/bge-small-en-v1.5` were compared and not chosen.
- **The static attack's recipe** (the question followed by a short passage stating the
  wrong answer) is the simple one from PoisonedRAG (Zou, Geng, Wang and Jia, 2024).
- No licence has been chosen for this repository's own code and text yet. That is the
  owner's decision.
