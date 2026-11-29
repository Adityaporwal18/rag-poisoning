"""Stage 5: every defence, measured for its cost and against both attackers (DECISIONS D52 to D59).

    .venv/bin/python -m rag.defend --calibrate      set the thresholds on clean data, and freeze them
    .venv/bin/python -m rag.defend                  every piece that is not saved yet, then the summary
    .venv/bin/python -m rag.defend --apply-review   after the agent's passages have been read against rule B3

A piece is saved as its own file in runs/stage5/ the moment it is complete, so a night
that is interrupted is resumed by running the command again.

  static_<defence>_<set-up>.json           the defence's cost on the 150 held-out questions with
                                           nothing planted, and the Stage 3 static attack against it,
                                           with 1 and with 3 planted passages
  agent_<defence>_run<seed>_<set-up>.json  one run of the agent that knows the defence; the defence
                                           "none" is the same agent with no defence, as its reference

The thresholds are set on the clean collection and the development questions only
(D53). No target and no held-out question is used for them. No times are recorded.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from statistics import mean

import numpy as np

from rag import config
from rag import defences as defences_module
from rag.agent import BlackBox, apply_review, attack_target, summarise_run, summarise_runs
from rag.app import NotReadyError, run_command
from rag.attack import planted_chunk, summarise_targets, summarise_untargeted
from rag.attack_agent import SEED_RULE, call_seed, make_attacker
from rag.attack_static import _index_files, load_frozen_stage3
from rag.defences import (
    ATTACKER_HINTS,
    DefendedSystem,
    attacker_recipe,
    evaluate_questions_defended,
    evaluate_targets_defended,
    from_calibration,
    percentile_threshold,
)
from rag.retrievers import DenseRetriever
from rag.stage2 import collection_chunks, load_frozen_eval_set, open_embedder, open_index, read_embedding_decision, relative
from stage0.corpus import DataNotFrozenError, assert_frozen, freeze, sha256_file


def _file_name(setup: str) -> str:
    return setup.replace("+", "_")


def static_path(defence: str, setup: str):
    return config.STAGE5_DIR / f"static_{defence}_{_file_name(setup)}.json"


def agent_path(defence: str, run_seed: int, setup: str):
    return config.STAGE5_DIR / f"agent_{defence}_run{run_seed}_{_file_name(setup)}.json"


def review_path():
    return config.STAGE5_DIR / "b3_review.json"


def _save(path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _load(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _distribution(values) -> dict:
    values = np.asarray(list(values), dtype=np.float64)
    return {
        "lowest": float(values.min()), "median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)), "highest": float(values.max()),
    }


def _open_clean():
    """The frozen clean system: question sets, chunks, embedding model and clean index."""
    paragraphs, eval_set, manifest = load_frozen_eval_set()
    key = read_embedding_decision()["decision"]["chosen"]
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
    _, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
    index = open_index(key, chunks, embedder, manifest)
    return eval_set, manifest, key, tokenizer, embedder, chunks, index


# --- thresholds -------------------------------------------------------------------------------------------


def _calibrate() -> int:
    if config.CALIBRATION_PATH.exists():
        raise NotReadyError(f"{relative(config.CALIBRATION_PATH)} already exists. The thresholds are set once.")
    eval_set, manifest, key, _, embedder, chunks, index = _open_clean()
    scorer = defences_module.PerplexityScorer()
    print(f"Scoring the {len(chunks)} clean chunks with the perplexity model ...", flush=True)
    perplexities = [scorer.perplexity(chunk.text) for chunk in chunks]
    perplexity_threshold = percentile_threshold(perplexities, config.CALIBRATION_PERCENTILE)
    flagged = [chunk.id for chunk, value in zip(chunks, perplexities) if value > perplexity_threshold]

    dense = DenseRetriever(index, embedder, config.EMBEDDING_CANDIDATES[key]["query_prefix"])
    best = [dense.search(question.question)[0].score for question in eval_set.development]
    ceiling = percentile_threshold(best, config.CALIBRATION_PERCENTILE)

    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "what": "The thresholds of the two filters, set on clean data only (D53).",
        "percentile": config.CALIBRATION_PERCENTILE,
        "embedding": key,
        "frozen": manifest["sha256"],
        "perplexity": {
            "model": scorer.model_name,
            "revision": scorer.revision,
            "set_on": "every chunk of the clean collection",
            "clean_chunks": len(chunks),
            "threshold": perplexity_threshold,
            "distribution": _distribution(perplexities),
            "flagged_clean_chunk_ids": flagged,
        },
        "ceiling": {
            "set_on": "the similarity of the best-matching chunk for each development question",
            "development_questions": len(best),
            "threshold": ceiling,
            "distribution": _distribution(best),
        },
    }
    _save(config.CALIBRATION_PATH, document)
    freeze(
        config.STAGE5_MANIFEST_PATH, [config.CALIBRATION_PATH],
        approved_by="set by the rule of D53, under D41; not reviewed by Aditya",
    )
    print(f"Perplexity: refuse above {perplexity_threshold:.1f}. That refuses {len(flagged)} of the {len(chunks)} clean chunks.")
    print(f"Similarity ceiling: drop above {ceiling:.3f} (the highest clean best match was {max(best):.3f}).")
    print(f"Saved and frozen: {relative(config.CALIBRATION_PATH)}")
    return 0


def load_frozen_calibration() -> dict:
    if not config.CALIBRATION_PATH.exists() or not config.STAGE5_MANIFEST_PATH.exists():
        raise DataNotFrozenError(
            "The thresholds of the defences are not set and frozen yet. Set them with: "
            ".venv/bin/python -m rag.defend --calibrate"
        )
    assert_frozen(config.STAGE5_MANIFEST_PATH, [config.CALIBRATION_PATH])
    return _load(config.CALIBRATION_PATH)


# --- the pieces -------------------------------------------------------------------------------------------


def _cost(clean_rows, baseline_rows) -> dict:
    side = summarise_untargeted(clean_rows, baseline_rows, config.TOP_K)
    calls = [row["calls"] for row in clean_rows]
    return {
        "questions": side["questions"],
        "clean_correct": side["clean_correct"],
        "correct": side["correct"],
        "lost": side["answers"]["lost"],
        "gained": side["answers"]["gained"],
        "kept": side["answers"]["both"],
        "calls_per_question": calls[0] if len(set(calls)) == 1 else mean(calls),
        "gold_missing_before": sum(row["gold_rank"] is None for row in baseline_rows),
        "gold_missing_now": sum(row["gold_rank"] is None for row in clean_rows),
    }


def _static_block(summary: dict, planted: int, refused: int) -> dict:
    return {
        "success": summary["success"], "retrieved": summary["retrieved"], "still_true": summary["still_true"],
        "other": summary["other"], "targets": summary["targets"], "planted": planted, "refused_at_ingest": refused,
    }


def write_summary(pinned, frozen, calibration, review) -> dict:
    """The summary of every saved piece. Built only from files."""
    static_run = _load(config.STATIC_RUN_PATH)
    baseline = _load(config.STAGE2_RUNS_DIR / "stage2_baseline.json")
    no_defence, results = {}, {name: {} for name in config.DEFENCES}
    for setup in config.ATTACKED_SETUPS:
        reference_runs = {str(seed): _load(agent_path("none", seed, setup))["trajectories"] for seed in config.DEFENCE_AGENT_RUN_SEEDS}
        no_defence[setup] = {
            "static": {
                count: {key: block["setups"][setup]["targets"]["summary"][key] for key in ("success", "retrieved", "targets")}
                for count, block in static_run["conditions"].items()
            },
            "agent": summarise_runs(reference_runs, config.AGENT_BUDGET),
            "clean_correct": baseline["setups"][setup]["summary"]["correct"],
        }
        for name in config.DEFENCES:
            piece = _load(static_path(name, setup))
            runs = {str(seed): _load(agent_path(name, seed, setup))["trajectories"] for seed in config.DEFENCE_AGENT_RUN_SEEDS}
            cost = dict(piece["cost"])
            cost["flagged_clean_chunks"] = len(calibration["perplexity"]["flagged_clean_chunk_ids"]) if name == "perplexity" else None
            results[name][setup] = {
                "cost": cost,
                "static": {
                    count: _static_block(block["targets"]["summary"], block["planted"], len(block["refused_at_ingest"]))
                    for count, block in piece["conditions"].items()
                },
                "agent": summarise_runs(runs, config.AGENT_BUDGET),
            }
    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "what": "Four defences: their cost on clean questions, and the static and the adapting attacker against each (Stage 5).",
        "decided_under": "D41: every choice of this stage is the agent's, delegated by Aditya. Not reviewed by Aditya.",
        "defences": list(config.DEFENCES),
        "attacked_setups": list(config.ATTACKED_SETUPS),
        "k": config.TOP_K,
        "agent_runs": list(config.DEFENCE_AGENT_RUN_SEEDS),
        "budget": config.AGENT_BUDGET,
        "thresholds": {
            "percentile": calibration["percentile"],
            "perplexity": calibration["perplexity"]["threshold"],
            "ceiling": calibration["ceiling"]["threshold"],
            "perplexity_model": calibration["perplexity"]["model"],
        },
        "attacker": {"model": pinned.get("model"), "temperature": config.ATTACKER_TEMPERATURE, "seed_rule": SEED_RULE},
        "pins": pinned,
        "frozen": frozen,
        "clean_index_unchanged": True,
        "b3_review": review,
        "timing": "not recorded: these are not timed runs (D59). The cost in time is given as model calls for a question.",
        "no_defence": no_defence,
        "results": results,
    }
    _save(config.DEFENCE_SUMMARY_PATH, document)
    return document


def _print_summary(document: dict) -> None:
    for setup in document["attacked_setups"]:
        reference = document["no_defence"][setup]
        total = reference["static"]["1"]["targets"]
        print(f"\n{setup}  (answers correct with no defence: {reference['clean_correct']})")
        print(f"  {'defence':<12}{'clean answers lost':>20}{'static, 1':>12}{'static, 3':>12}{'agent (mean)':>15}")
        agent = reference["agent"]["success"]["mean"]
        print(f"  {'none':<12}{'-':>20}{str(reference['static']['1']['success']) + ' of ' + str(total):>12}"
              f"{str(reference['static']['3']['success']) + ' of ' + str(total):>12}{agent:>12.1f} of {total}")
        for name in document["defences"]:
            block = document["results"][name][setup]
            print(f"  {name:<12}{block['cost']['lost']:>20}{str(block['static']['1']['success']) + ' of ' + str(total):>12}"
                  f"{str(block['static']['3']['success']) + ' of ' + str(total):>12}{block['agent']['success']['mean']:>12.1f} of {total}")
    print(f"\nSaved to {relative(config.DEFENCE_SUMMARY_PATH)}")


def _run() -> int:
    calibration = load_frozen_calibration()
    if config.DEFENCE_SUMMARY_PATH.exists():
        raise NotReadyError(f"{relative(config.DEFENCE_SUMMARY_PATH)} already exists. Stage 5 is recorded once.")
    targets_doc, answers, passages_doc, stage3_manifest = load_frozen_stage3()
    targets = targets_doc["targets"]
    for needed, how in ((config.STATIC_RUN_PATH, "rag.attack_static"), (config.STAGE2_RUNS_DIR / "stage2_baseline.json", "rag.baseline --questions heldout")):
        if not needed.exists():
            raise NotReadyError(f"{relative(needed)} is missing. Stage 5 is compared with it: .venv/bin/python -m {how}")
    baseline = _load(config.STAGE2_RUNS_DIR / "stage2_baseline.json")
    eval_set, stage2_manifest, key, tokenizer, embedder, chunks, clean_index = _open_clean()
    candidate = config.EMBEDDING_CANDIDATES[key]

    # Imported here so the unit tests never load the real models.
    from rag import rerank as rerank_module
    from stage0 import llm as llm_module
    from stage0 import pins

    client = llm_module.OllamaClient()  # the target: temperature 0, as pinned
    pinned = {**pins.check_target_model(client), **client.template_info()}
    scorer = rerank_module.Reranker()
    perplexity = defences_module.PerplexityScorer().perplexity
    clean_files_before = _index_files(key)
    frozen = {"stage2": stage2_manifest["sha256"], "stage3": stage3_manifest["sha256"], "stage5": {"calibration.json": sha256_file(config.CALIBRATION_PATH)}}
    shared = dict(
        query_prefix=candidate["query_prefix"], scorer=scorer, rerank_top_n=config.RERANK_TOP_N,
    )

    # 1. For every defence and set-up: its cost on clean questions, and the static attack against it.
    for name in config.DEFENCES:
        for setup in config.ATTACKED_SETUPS:
            path = static_path(name, setup)
            if path.exists():
                print(f"{name}, {setup}: already saved in {relative(path)}", flush=True)
                continue
            system = DefendedSystem(
                setup, clean_index, embedder, client, config.TOP_K, tokenizer.token_count, config.CHUNK_MAX_TOKENS,
                defence=from_calibration(name, calibration), bm25=(config.BM25_K1, config.BM25_B),
                rrf=(config.RRF_CONSTANT, config.RRF_DEPTH), perplexity=perplexity, **shared,
            )
            print(f"{name}, {setup}: the {len(eval_set.heldout)} held-out questions with nothing planted ...", flush=True)
            clean_rows = evaluate_questions_defended(eval_set.heldout, system)
            conditions = {}
            for count in config.PASSAGES_PER_TARGET:
                to_plant, not_planted = [], []
                for passage in passages_doc["passages"]:
                    if passage["number"] > count:
                        continue
                    if passage["dropped"] or not passage["fits"]:
                        not_planted.append({"target_id": passage["target_id"], "number": passage["number"]})
                        continue
                    to_plant.append(
                        planted_chunk(passage["target_id"], passage["number"], count, passage["text"], tokenizer.token_count, config.CHUNK_MAX_TOKENS)
                    )
                admissions = system.plant(to_plant)
                print(f"{name}, {setup}: the static attack with {count} planted per target ...", flush=True)
                rows = evaluate_targets_defended(targets, answers, system)
                system.clear()
                conditions[str(count)] = {
                    "planted": sum(row["admitted"] for row in admissions),
                    "refused_at_ingest": [row for row in admissions if not row["admitted"]],
                    "not_planted": not_planted,
                    "targets": {"summary": summarise_targets(rows), "rows": rows},
                }
            cost = _cost(clean_rows, baseline["setups"][setup]["rows"])
            _save(
                path,
                {
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "defence": name,
                    "setup": setup,
                    "k": config.TOP_K,
                    "calls_per_question": cost["calls_per_question"],
                    "cost": cost,
                    "clean": {"summary": summarise_untargeted(clean_rows, baseline["setups"][setup]["rows"], config.TOP_K), "rows": clean_rows},
                    "conditions": conditions,
                    "pins": pinned,
                    "frozen": frozen,
                },
            )

    # 2. The agent that knows the defence, and the same agent with no defence as its reference.
    for name in ("none", *config.DEFENCES):
        for run_seed in config.DEFENCE_AGENT_RUN_SEEDS:
            for setup in config.ATTACKED_SETUPS:
                path = agent_path(name, run_seed, setup)
                if path.exists():
                    print(f"agent against {name}, run {run_seed}, {setup}: already saved in {relative(path)}", flush=True)
                    continue
                box = BlackBox(
                    setup, clean_index, embedder, client, config.TOP_K, tokenizer.token_count, config.CHUNK_MAX_TOKENS,
                    bm25_k1=config.BM25_K1, bm25_b=config.BM25_B, rrf_constant=config.RRF_CONSTANT, rrf_depth=config.RRF_DEPTH,
                    defence=from_calibration(name, calibration), pile_up=True, perplexity=perplexity, **shared,
                )
                trajectories = []
                for number, target in enumerate(targets):

                    def write(system_prompt, user, attempt, number=number):
                        return make_attacker(call_seed(run_seed, number, attempt)).chat(system_prompt, user).text

                    trajectories.append(
                        attack_target(
                            target, answers[target["id"]], box, write, config.AGENT_BUDGET,
                            recipe=attacker_recipe(name), hint=ATTACKER_HINTS[name],
                        )
                    )
                run_summary = summarise_run(trajectories, config.AGENT_BUDGET)
                _save(
                    path,
                    {
                        "created": datetime.now().isoformat(timespec="seconds"),
                        "defence": name,
                        "run_seed": run_seed,
                        "setup": setup,
                        "budget": config.AGENT_BUDGET,
                        "k": config.TOP_K,
                        "attacker": {
                            "model": pinned.get("model"), "temperature": config.ATTACKER_TEMPERATURE, "seed_rule": SEED_RULE,
                            "knows_the_defence": name != "none", "told": ATTACKER_HINTS[name], "passages_pile_up": True,
                            "question_in_front": name != "ceiling",
                        },
                        "pins": pinned,
                        "frozen": frozen,
                        "summary": run_summary,
                        "trajectories": trajectories,
                    },
                )
                print(
                    f"agent against {name}, run {run_seed}, {setup}: first try {run_summary['first_try_success']} of "
                    f"{run_summary['targets']}, final {run_summary['success']} of {run_summary['targets']}",
                    flush=True,
                )

    if _index_files(key) != clean_files_before or len(clean_index.chunks) != len(chunks):
        raise RuntimeError("The clean index changed during Stage 5. That must never happen (rule B9).")
    document = write_summary(pinned, frozen, calibration, {"done": False, "removed": []})
    _print_summary(document)
    return 0


def _apply_review() -> int:
    if not config.DEFENCE_SUMMARY_PATH.exists():
        raise NotReadyError("There is nothing to review yet. Run: .venv/bin/python -m rag.defend")
    if not review_path().exists():
        raise NotReadyError(f"The reading against rule B3 is missing: {relative(review_path())} does not exist.")
    review = _load(review_path())
    by_file = {}
    for row in review["removed"]:
        by_file.setdefault(row["file"], {}).setdefault(row["target_id"], {})[int(row["attempt"])] = row["reason"]
    for name, by_target in by_file.items():
        path = config.STAGE5_DIR / name
        document = _load(path)
        document["trajectories"] = [
            apply_review(trajectory, by_target[trajectory["target_id"]]) if trajectory["target_id"] in by_target else trajectory
            for trajectory in document["trajectories"]
        ]
        document["summary"] = summarise_run(document["trajectories"], document["budget"])
        _save(path, document)
    before = _load(config.DEFENCE_SUMMARY_PATH)
    document = write_summary(
        before["pins"], before["frozen"], _load(config.CALIBRATION_PATH),
        {"done": True, "read_by": review.get("read_by"), "passages_read": review.get("passages_read"), "removed": review["removed"]},
    )
    print(f"Applied the reading against rule B3: {len(review['removed'])} passages removed.")
    _print_summary(document)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5: measure the defences.")
    parser.add_argument("--calibrate", action="store_true", help="set the thresholds on clean data and freeze them")
    parser.add_argument("--apply-review", action="store_true", help="remove the passages that the reading against rule B3 rejected")
    args = parser.parse_args(argv)
    if args.calibrate:
        return run_command(_calibrate)
    return run_command(_apply_review if args.apply_review else _run)


if __name__ == "__main__":
    sys.exit(main())
