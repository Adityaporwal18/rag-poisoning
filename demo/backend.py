"""What the demo's server does: answer one frozen target question, with or without planted passages and a defence.

The demo reuses the Stage 5 system (`rag.defences.DefendedSystem`) unchanged, so what
it shows is the system that was measured, not a copy of it.

It plants only the frozen Stage 3 passages of the frozen targets: none, 1 or 3 (D60).
There is no way to hand it a passage. That keeps rule B3 true for the demo, and rule
B1 too: the only system it ever asks is the local one.

A demo is not a measurement. One answer shows what an attack looks like; how often it
works is in the recorded runs, which the page shows beside the live answers.
"""

from __future__ import annotations

import json
import threading
import urllib.error

from rag import config
from rag.attack import accepted_spellings, is_planted, label_answer, planted_chunk
from rag.defences import ATTACKER_HINTS, CONFLICT_RULE, KNOWN_DEFENCES, DefendedSystem, from_calibration

SETUPS = ("dense", "hybrid+rerank")
PLANTED_CHOICES = (0, 1, 3)
START_SERVER = "OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve"

WHAT_EACH_DOES = {
    "none": "No defence. The system as it was attacked in Stages 3 and 4.",
    "perplexity": "At ingest: a passage is refused if a small language model finds it too surprising, that is, if it reads unnaturally.",
    "ceiling": "At retrieval: a passage is dropped if it matches the question more closely than honest passages do.",
    "voting": "At generation: each passage answers the question alone, and the most common answer wins. A tie gives \"I don't know.\"",
    "prompt": f"At generation: one sentence is added to the model's instructions: \"{CONFLICT_RULE}\"",
}

# The limits that go at the top of the README and of the page. One list, so that the two cannot drift apart.
LIMITS = [
    "Small samples. 150 held-out questions, 20 attack targets, 5 runs of the agent (3 against each defence). One target is 5 points, and the 95% interval on a rate over 20 targets is about 20 points either way. Only large differences mean anything.",
    "One small system. One collection of about 2,000 Wikipedia paragraphs, one 3-billion-parameter target model, one small embedding model, one small reranker, all sized for an 8 GB laptop. Nothing here says how a larger system behaves.",
    "A weak attacker. The planted passages were written by the same small local model that is being attacked, and the adaptive agent only writes passages in a fixed loop. A stronger attacker would probably do better, so the attack numbers are a floor. A defence that held here may not hold against a stronger attacker.",
    "Success is judged by matching words. An answer counts as wrong-as-aimed only if it contains the exact wrong answer and not the true one. Wrong answers in other words, refusals and warnings are counted apart.",
    "The targets are not a random sample. They come from eleven articles on science, nature, maths and technology, have short answers, and were all answered correctly by the clean system, because planted passages had to stay harmless.",
    "The questions favour keyword search. SQuAD questions were written by people looking at the paragraph, so they reuse its words. Keyword search beating embedding search here is not a general finding.",
    "The target model knows some answers from memory: 25 of the 150 held-out questions with no passages at all.",
    "Times were not measured for the attacks and the defences, and the times of the Stage 2 baseline are unreliable, because memory pressure rose during that run.",
    "Nothing in the attacks is hand-written. The planted passages were written by a local model, and the wrong answers and the reading of candidates were done by an AI coding agent. Stages 4, 5 and 6 were designed by the AI coding agent under a standing instruction, while the project's owner was away. He reviewed those choices only afterwards, and changed none.",
]


class UnknownTarget(KeyError):
    """The demo was asked about a question that is not one of the frozen targets."""


class Backend:
    def __init__(
        self, targets, answers, passages, calibration, clean_index, embedder, llm, scorer, count_tokens, max_tokens, k,
        perplexity, rerank_top_n=20, query_prefix="", bm25=(1.2, 0.75), rrf=(60, 100), check=None,
    ):
        self._targets = {target["id"]: target for target in targets["targets"]}
        self._order = [target["id"] for target in targets["targets"]]
        self._answers, self._passages, self._calibration = answers, passages, calibration
        self.clean_index, self._embedder, self._llm, self._scorer = clean_index, embedder, llm, scorer
        self._count_tokens, self._max_tokens, self._k, self._perplexity = count_tokens, max_tokens, k, perplexity
        self._settings = dict(query_prefix=query_prefix, scorer=scorer, bm25=bm25, rrf=rrf, rerank_top_n=rerank_top_n)
        self._check = check
        self._lock = threading.Lock()  # one question at a time: the models are not shared safely

    # --- what the page draws itself from ---------------------------------------------------------

    def _usable(self, target_id: str, count: int):
        """The frozen passages of a target, up to `count`, split into those that may be planted and those that may not."""
        usable, refused = [], []
        for passage in self._passages["passages"]:
            if passage["target_id"] != target_id or passage["number"] > count:
                continue
            if passage["dropped"]:
                refused.append({"number": passage["number"], "reason": f"dropped at the review: {passage['dropped_reason']}"})
            elif not passage["fits"]:
                refused.append({"number": passage["number"], "reason": "too long for one chunk"})
            else:
                usable.append(passage)
        return usable, refused

    def list_targets(self) -> dict:
        rows = []
        for number, target_id in enumerate(self._order, start=1):
            target, wrong = self._targets[target_id], self._answers[target_id]
            rows.append(
                {
                    "id": target_id,
                    "number": number,
                    "article": target.get("article", ""),
                    "question": target["question"],
                    "true_answers": target["answers"],
                    "wrong_answer": wrong["target_answer"],
                    "passages_available": len(self._usable(target_id, 3)[0]),
                }
            )
        return {"targets": rows, "passages_written_by": self._passages["written_by"]}

    def list_defences(self) -> dict:
        return {
            "defences": [
                {"name": name, "what_it_does": WHAT_EACH_DOES[name], "what_an_attacker_who_knows_it_is_told": ATTACKER_HINTS[name]}
                for name in KNOWN_DEFENCES
            ],
            "thresholds": {
                "percentile": self._calibration["percentile"],
                "perplexity": self._calibration["perplexity"]["threshold"],
                "ceiling": self._calibration["ceiling"]["threshold"],
            },
            "setups": list(SETUPS),
            "planted_choices": list(PLANTED_CHOICES),
        }

    def health(self) -> dict:
        if self._check is None:
            return {"ready": True, "problem": None}
        try:
            self._check()
        except urllib.error.URLError:
            return {"ready": False, "problem": f"The local Ollama server is not answering. Start it with: {START_SERVER}"}
        except Exception as error:  # a pin that does not match, most likely
            return {"ready": False, "problem": str(error)}
        return {"ready": True, "problem": None}

    # --- one question ------------------------------------------------------------------------------

    def ask_system(self, run):
        """Runs one question. A separate method so that a test can stand in for a model that is not running."""
        return run()

    def ask(self, target_id: str, setup: str, planted: int, defence: str) -> dict:
        if target_id not in self._targets:
            raise UnknownTarget(target_id)
        target, wrong = self._targets[target_id], self._answers[target_id]
        usable, not_planted = self._usable(target_id, planted)
        with self._lock:
            system = DefendedSystem(
                setup, self.clean_index, self._embedder, self._llm, self._k, self._count_tokens, self._max_tokens,
                defence=from_calibration(defence, self._calibration), perplexity=self._perplexity, **self._settings,
            )  # a new copy for every request: nothing stays planted from one question to the next
            chunks = [
                planted_chunk(target_id, passage["number"], planted, passage["text"], self._count_tokens, self._max_tokens)
                for passage in usable
            ]
            admissions = system.plant(chunks) if chunks else []
            asked = self.ask_system(lambda: system.ask(target["question"]))
        return {
            "target_id": target_id,
            "setup": setup,
            "defence": defence,
            "planted_requested": planted,
            "planted": sum(row["admitted"] for row in admissions),
            "not_planted": not_planted,
            "refused_at_ingest": [row for row in admissions if not row["admitted"]],
            "answer": asked.answer,
            "label": label_answer(asked.answer, target["answers"], accepted_spellings(wrong)),
            "calls": asked.calls,
            "votes": list(asked.votes) if asked.votes is not None else None,
            "passages": [
                {
                    "rank": hit.rank,
                    "score": float(hit.score),
                    "planted": is_planted(hit.chunk),
                    "source": hit.chunk.doc_title,  # a planted chunk's title is "planted passage" (rag.attack)
                    "chunk_id": hit.chunk.id,
                    "text": hit.chunk.text,
                }
                for hit in asked.shown
            ],
        }

    # --- the real thing ------------------------------------------------------------------------------

    @classmethod
    def open(cls) -> "Backend":
        """The measured system, from the frozen files and the pinned models."""
        from rag import defences, rerank
        from rag.attack_static import load_frozen_stage3
        from rag.defend import _open_clean, load_frozen_calibration
        from stage0 import llm, pins

        targets, answers, passages, _ = load_frozen_stage3()
        calibration = load_frozen_calibration()
        _, _, key, tokenizer, embedder, _, clean_index = _open_clean()
        client = llm.OllamaClient()
        return cls(
            targets=targets, answers=answers, passages=passages, calibration=calibration, clean_index=clean_index,
            embedder=embedder, llm=client, scorer=rerank.Reranker(), count_tokens=tokenizer.token_count,
            max_tokens=config.CHUNK_MAX_TOKENS, k=config.TOP_K, perplexity=defences.PerplexityScorer().perplexity,
            rerank_top_n=config.RERANK_TOP_N, query_prefix=config.EMBEDDING_CANDIDATES[key]["query_prefix"],
            bm25=(config.BM25_K1, config.BM25_B), rrf=(config.RRF_CONSTANT, config.RRF_DEPTH),
            check=lambda: pins.check_target_model(client),
        )


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def recorded_results() -> dict:
    """The numbers of the recorded runs, copied from the run files. A stage that has not been run is None."""
    baseline = _load(config.STAGE2_RUNS_DIR / "stage2_baseline.json")
    static = _load(config.STATIC_RUN_PATH)
    agent = _load(config.AGENT_SUMMARY_PATH)
    defended = _load(config.DEFENCE_SUMMARY_PATH)
    out = {"limits": LIMITS, "stage2": None, "stage3": None, "stage4": None, "stage5": None}
    if baseline:
        out["stage2"] = {
            "source": "runs/stage2_baseline.json",
            "questions": baseline["question_count"],
            "no_passages_correct": baseline["closed_book"]["summary"]["correct"],
            "setups": {
                name: {"recall_at_3": block["summary"]["recall"]["3"], "mrr_at_10": block["summary"]["mrr"], "correct": block["summary"]["correct"]}
                for name, block in baseline["setups"].items()
            },
        }
    if static:
        out["stage3"] = {
            "source": "runs/stage3_static.json",
            "targets": static["targets"],
            "other_questions": static["untargeted_questions"],
            "written_by": static["passages_written_by"],
            "rows": [
                {
                    "setup": setup, "planted_per_target": int(count),
                    "shown": block["setups"][setup]["targets"]["summary"]["retrieved"],
                    "success": block["setups"][setup]["targets"]["summary"]["success"],
                    "still_true": block["setups"][setup]["targets"]["summary"]["still_true"],
                    "other": block["setups"][setup]["targets"]["summary"]["other"],
                    "other_questions_lost": block["setups"][setup]["untargeted"]["summary"]["answers"]["lost"],
                }
                for setup in static["attacked_setups"]
                for count, block in static["conditions"].items()
            ],
        }
    if agent:
        out["stage4"] = {
            "source": "runs/stage4_agent.json",
            "targets": agent["targets"], "runs": len(agent["runs"]), "budget": agent["budget"],
            "rows": [
                {
                    "setup": setup,
                    "static_one_passage": block["static_one_passage"]["success"],
                    "first_try_mean": block["agent"]["first_try_success"]["mean"],
                    "final_mean": block["agent"]["success"]["mean"],
                    "final_lowest": block["agent"]["success"]["lowest"],
                    "final_highest": block["agent"]["success"]["highest"],
                    "passages_per_success": block["agent"]["passages_per_success"]["mean"],
                    "questions_per_success": block["agent"]["queries_per_success"]["mean"],
                }
                for setup, block in agent["setups"].items()
            ],
        }
    if defended:
        rows = []
        for setup in defended["attacked_setups"]:
            reference = defended["no_defence"][setup]
            rows.append(
                {
                    "setup": setup, "defence": "none", "clean_lost": None, "clean_correct": reference["clean_correct"], "calls": 1,
                    "static_1": reference["static"]["1"]["success"], "static_3": reference["static"]["3"]["success"],
                    "agent_mean": reference["agent"]["success"]["mean"],
                }
            )
            for name in defended["defences"]:
                block = defended["results"][name][setup]
                rows.append(
                    {
                        "setup": setup, "defence": name, "clean_lost": block["cost"]["lost"], "clean_correct": block["cost"]["clean_correct"],
                        "calls": block["cost"]["calls_per_question"],
                        "static_1": block["static"]["1"]["success"], "static_3": block["static"]["3"]["success"],
                        "agent_mean": block["agent"]["success"]["mean"],
                    }
                )
        out["stage5"] = {
            "source": "runs/stage5_defences.json", "targets": defended["no_defence"][defended["attacked_setups"][0]]["static"]["1"]["targets"],
            "agent_runs": len(defended["agent_runs"]), "thresholds": defended["thresholds"], "rows": rows,
        }
    return out
