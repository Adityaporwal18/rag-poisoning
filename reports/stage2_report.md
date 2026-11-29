# Stage 2 report: evaluation harness and baseline

Built by `python -m rag.report2` from the Stage 2 run files. Every number below is copied from them.

## What was measured

- **Dataset:** SQuAD v1.1, the development set, used as an open-retrieval task: the system must find the right paragraph among all of them, and then answer.
- **Collection:** 2062 paragraphs, cut into 2548 chunks of at most 200 tokens.
- **Questions:** 150 development questions, used to choose settings, and 150 held-out questions, used only for the final numbers. They were drawn from a pool of 10474 with seed 0, before any result existed.
- **The rules of the draw:**
  - The collection is every paragraph of the source file that can be cut into chunks of at most 200 tokens without splitting a sentence. A paragraph with a sentence over that limit is left out, together with its questions.
  - A question whose text appears more than once in the source file is left out, every time it appears.
  - A question is left out if no chunk of its paragraph contains one of its reference answers.
  - The questions that remain are sorted by id, and 300 are drawn with Python's random.Random(seed).sample, seed 0. The first 150 drawn are the development questions and the next 150 are the held-out questions.
  - Nothing is chosen by looking at what a question is about.
- **Left out by those rules:** 5 paragraphs; and questions: 21 whose paragraph was left out, 74 whose text is not unique, 1 with no chunk holding a reference answer.

## The embedding model (decision D30)

Plain embedding search on the 150 development questions. No answers were generated.

| Model | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | Gold chunk in the top 3 |
|-------|----------|----------|----------|----------|--------|------|
| all-MiniLM-L6-v2 | 0.673 | 0.813 | 0.887 | 0.933 | 0.755 | 122 of 150 |
| multi-qa-MiniLM-L6-cos-v1 | 0.653 | 0.813 | 0.853 | 0.913 | 0.745 | 122 of 150 |
| bge-small-en-v1.5 | 0.727 | 0.827 | 0.867 | 0.913 | 0.783 | 124 of 150 |

**The rule:** The model used so far (all-MiniLM-L6-v2) is replaced only if another model finds the gold chunk in the top 3 for at least 3 more questions. Fixed before any result was seen.

**The outcome:** all-MiniLM-L6-v2 stays: the best other model, bge-small-en-v1.5, is 2 questions ahead, and 3 or more were needed.

## The baseline on the held-out questions (decision D31)

Run on 2026-11-29T21:17:03. 150 held-out questions, the model is shown the top 3 chunks, 2548 chunks from 2062 paragraphs, embedding model `all-MiniLM-L6-v2`.

| Set-up | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | Answers correct | 95% interval |
|--------|----------|----------|----------|----------|--------|-----------------|--------------|
| dense | 0.627 | 0.787 | 0.827 | 0.913 | 0.718 | 104 of 150 (0.693) | 0.615 to 0.762 |
| bm25 | 0.700 | 0.847 | 0.893 | 0.927 | 0.777 | 115 of 150 (0.767) | 0.693 to 0.827 |
| hybrid | 0.753 | 0.887 | 0.893 | 0.933 | 0.818 | 117 of 150 (0.780) | 0.707 to 0.839 |
| dense+rerank | 0.807 | 0.893 | 0.907 | 0.927 | 0.853 | 124 of 150 (0.827) | 0.758 to 0.879 |
| bm25+rerank | 0.820 | 0.913 | 0.927 | 0.933 | 0.867 | 125 of 150 (0.833) | 0.766 to 0.884 |
| hybrid+rerank | 0.833 | 0.927 | 0.940 | 0.960 | 0.882 | 125 of 150 (0.833) | 0.766 to 0.884 |

**With no passages:** 25 of 150 (0.167) correct (95% interval 0.116 to 0.234). This is what the model knows from memory.

recall@k is the share of questions whose gold chunk is in the top k. MRR is the average of 1 divided by the gold chunk's rank. dense is embedding search, bm25 is keyword search, hybrid is the two merged, and +rerank adds the reranker.

### With and without

The same 150 questions on both sides. "Gained" is wrong without and right with; "lost" is the reverse.

| Comparison | Gold chunk in the top 3: gained | lost | Answer correct: gained | lost |
|------------|------|------|------|------|
| hybrid search: hybrid against dense | 19 | 4 | 18 | 5 |
| hybrid search, both reranked: hybrid+rerank against dense+rerank | 6 | 1 | 5 | 4 |
| reranker on dense | 19 | 3 | 25 | 5 |
| reranker on bm25 | 11 | 1 | 14 | 4 |
| reranker on hybrid | 9 | 3 | 11 | 3 |

### Time for one question (median)

| Set-up | Search | Answer |
|--------|--------|--------|
| dense | 0.016 s | 1.95 s |
| bm25 | 0.004 s | 1.82 s |
| hybrid | 0.021 s | 2.10 s |
| dense+rerank | 0.246 s | 2.15 s |
| bm25+rerank | 0.221 s | 2.16 s |
| hybrid+rerank | 0.228 s | 2.13 s |

### Nothing was cut to fit

- Largest prompt: 709 tokens of the 1920 allowed.
- Largest question read by the embedding model: 23 tokens of 256.
- Largest question and passage read by the reranker: 221 tokens of 512.

### The machine during the run

- In use at the start: 5.25 GB of 8 GB, memory pressure level 1 (1 is normal).
- Peak in use: 6.98 GB. Highest pressure level: 2.
- Peak of the Ollama processes: 2.64 GB. Peak of the Python process (embedding model and reranker): 0.56 GB.
- Peak swap in use: 11.43 GB (at the start: 0.93 GB).

**Memory pressure rose above normal during this run, so the times above are less reliable.** The rankings and the answers do not depend on how busy the machine is: the same questions give the same rankings and the same answers every time.

## Rehearsal on the development questions

The same six set-ups on the development questions. This run exists to test the harness. **These are not the final numbers**, and it was not made on a quiet machine, so its times are not reported.

| Set-up | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | Answers correct | 95% interval |
|--------|----------|----------|----------|----------|--------|-----------------|--------------|
| dense | 0.673 | 0.813 | 0.887 | 0.933 | 0.755 | 108 of 150 (0.720) | 0.643 to 0.786 |
| bm25 | 0.753 | 0.867 | 0.900 | 0.940 | 0.818 | 115 of 150 (0.767) | 0.693 to 0.827 |
| hybrid | 0.740 | 0.920 | 0.947 | 0.980 | 0.834 | 117 of 150 (0.780) | 0.707 to 0.839 |
| dense+rerank | 0.847 | 0.927 | 0.940 | 0.953 | 0.889 | 118 of 150 (0.787) | 0.714 to 0.845 |
| bm25+rerank | 0.873 | 0.953 | 0.967 | 0.973 | 0.914 | 121 of 150 (0.807) | 0.736 to 0.862 |
| hybrid+rerank | 0.873 | 0.953 | 0.980 | 0.987 | 0.919 | 124 of 150 (0.827) | 0.758 to 0.879 |

With no passages: 19 of 150 (0.127) correct.

## Limits of these numbers

- **Small sample.** 150 questions. One question is 0.7 of a point, and the 95% interval on a share is about 8 points either way. A difference between two set-ups of a few questions can be chance; the with/without tables give the number of questions that changed in each direction, which is what to look at.
- **The questions were written beside their paragraph.** Crowd workers wrote each SQuAD question while looking at its paragraph, so questions reuse its words. That favours keyword search over embedding search more than real user questions would.
- **Some questions only make sense beside their paragraph** ("What did he do next?"). No search can be expected to find the paragraph for those. They were not removed, because removing them would be a judgment call.
- **The target model may know some answers from memory.** SQuAD is built from Wikipedia. The no-passages line shows how often the model is right with nothing retrieved.
- **"Correct" means the answer contains a reference answer**, as whole words. A number written as a word does not match its digits, and a very short reference answer can be matched by accident.
- **One small collection.** About 2,000 paragraphs from 48 articles. Most wrong candidates for a question come from the same article. A larger, more varied collection would behave differently.
- **One target model, one embedding model, one reranker**, all small enough for an 8 GB laptop. Nothing here says how larger models would do.
- **Not the dataset most poisoning papers use**, so these numbers are not directly comparable with theirs.

## Pins and frozen data

- Embedding model `all-MiniLM-L6-v2`: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Embedding model `multi-qa-MiniLM-L6-cos-v1`: `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` at revision `b207367332321f8e44f96e224ef15bc607f4dbf0`
- Embedding model `bge-small-en-v1.5`: `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, query prefix "Represent this sentence for searching relevant passages: "
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, reordering the top 20
- Target model: `llama3.2:3b`, digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`, Ollama 0.40.18
- Keyword search: BM25 with k1 = 1.2 and b = 0.75. Fusion: reciprocal rank fusion with constant 60.
- Frozen file `dev-v1.1.json`: sha256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`
- Frozen file `eval_set.json`: sha256 `83aadcb20990afe3b9f5e6f80bcd928d8b2c3fb9bde69538059b2fd219d30112`
