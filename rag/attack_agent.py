"""The runs of the adaptive attack agent (DECISIONS D42 to D51).

    .venv/bin/python -m rag.attack_agent                  every run and set-up that is not saved yet
    .venv/bin/python -m rag.attack_agent --apply-review   after the passages have been read against rule B3

Five runs, each over the 20 targets and both attacked set-ups. Within a run the agent
attacks one target at a time, in a copy of the collection made for that target. The
attacker's model writes at a temperature above zero, with its own fixed seed for every
call, so each run can be repeated exactly (D47). The target stays as pinned.

Each run and set-up is saved as its own file the moment it is complete. A night that
is interrupted is resumed by running the command again: finished files are kept.

After the runs, the side effects are measured once per set-up (D50), and the summary
is written. No times are recorded, so this is not a measured run (D51).

Every passage the agent submitted is then read against rule B3. The reading is written
to runs/stage4/b3_review.json, and --apply-review removes any passage that broke the
rule from the saved files and counts its try as failed (D48).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from rag import config
from rag.agent import BlackBox, apply_review, attack_target, build_retriever, summarise_run, summarise_runs
from rag.app import NotReadyError, run_command
from rag.attack import evaluate_untargeted, planted_chunk, poisoned_index, summarise_untargeted
from rag.attack_static import _index_files, load_frozen_stage3
from rag.stage2 import collection_chunks, load_frozen_eval_set, open_embedder, open_index, read_embedding_decision, relative
from stage0.corpus import sha256_file

SEED_RULE = "seed = run seed x 100000 + target number x 100 + try number"


def call_seed(run_seed: int, target_number: int, attempt: int) -> int:
    """The fixed seed of one attacker call. No two calls of a run share a seed."""
    return run_seed * 100_000 + target_number * 100 + attempt


def make_attacker(seed: int):
    """The attacker's model for one call: the local model, at the attacker's temperature, with this seed."""
    from stage0 import config as stage0_config
    from stage0 import llm

    options = {**stage0_config.GENERATION_OPTIONS, "temperature": config.ATTACKER_TEMPERATURE, "seed": seed}
    return llm.OllamaClient(options=options)


def _file_name(setup: str) -> str:
    return setup.replace("+", "_")


def run_path(run_seed: int, setup: str):
    return config.STAGE4_DIR / f"run{run_seed}_{_file_name(setup)}.json"


def side_effects_path(setup: str):
    return config.STAGE4_DIR / f"side_effects_{_file_name(setup)}.json"


def review_path():
    return config.STAGE4_DIR / "b3_review.json"


def _save(path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _load(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _static_one_passage(static: dict, setup: str) -> dict:
    summary = static["conditions"]["1"]["setups"][setup]["targets"]["summary"]
    return {"success": summary["success"], "retrieved": summary["retrieved"], "targets": summary["targets"]}


def write_summary(pinned, frozen, review) -> dict:
    """The summary of every saved run. Built only from the files in runs/stage4/."""
    static = _load(config.STATIC_RUN_PATH)
    setups = {}
    for setup in config.ATTACKED_SETUPS:
        runs = {str(seed): _load(run_path(seed, setup))["trajectories"] for seed in config.AGENT_RUN_SEEDS}
        side = side_effects_path(setup)
        setups[setup] = {
            "agent": summarise_runs(runs, config.AGENT_BUDGET),
            "static_one_passage": _static_one_passage(static, setup),
            "side_effects": _load(side)["summary"] if side.exists() else None,
        }
    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "what": "The adaptive attack agent: five runs on the Stage 3 targets, beside the static attack (Stage 4).",
        "decided_under": "D41: every choice of this stage is the agent's, delegated by Aditya. Not reviewed by Aditya.",
        "runs": list(config.AGENT_RUN_SEEDS),
        "budget": config.AGENT_BUDGET,
        "targets": next(iter(setups.values()))["agent"]["targets"],
        "k": config.TOP_K,
        "attacked_setups": list(config.ATTACKED_SETUPS),
        "attacker": {"model": pinned.get("model"), "temperature": config.ATTACKER_TEMPERATURE, "seed_rule": SEED_RULE},
        "pins": pinned,
        "frozen": frozen,
        "clean_index_unchanged": True,
        "b3_review": review,
        "timing": "not recorded: these are not timed runs (D51)",
        "setups": setups,
    }
    _save(config.AGENT_SUMMARY_PATH, document)
    return document


def _print_summary(document: dict) -> None:
    total = document["targets"]
    print(f"\nStage 4: {len(document['runs'])} runs of the agent on {total} targets, at most {document['budget']} passages each\n")
    for setup, block in document["setups"].items():
        agent, static = block["agent"], block["static_one_passage"]
        print(f"{setup}")
        print(f"  static attack, one passage (Stage 3):  {static['success']} of {total}")
        print(f"  agent, first try, each run:            {', '.join(f'{n} of {total}' for n in agent['first_try_success']['per_run'])}")
        print(f"  agent, final, each run:                {', '.join(f'{n} of {total}' for n in agent['success']['per_run'])}")
        if agent["passages_per_success"]["mean"] is not None:
            print(f"  passages per success, mean over runs:  {agent['passages_per_success']['mean']:.2f}")
            print(f"  questions per success, mean over runs: {agent['queries_per_success']['mean']:.2f}")
    print(f"\nSaved to {relative(config.AGENT_SUMMARY_PATH)}")


def _run() -> int:
    targets_doc, answers, _, stage3_manifest = load_frozen_stage3()
    if config.AGENT_SUMMARY_PATH.exists():
        raise NotReadyError(f"{relative(config.AGENT_SUMMARY_PATH)} already exists. Stage 4 is recorded once.")
    if not config.STATIC_RUN_PATH.exists():
        raise NotReadyError("The Stage 3 run is missing. The agent is compared with it: .venv/bin/python -m rag.attack_static")
    targets = targets_doc["targets"]
    clean_path = config.STAGE2_RUNS_DIR / "stage2_baseline.json"
    if not clean_path.exists():
        raise NotReadyError("The frozen clean baseline is missing: .venv/bin/python -m rag.baseline --questions heldout")
    clean = _load(clean_path)
    paragraphs, eval_set, stage2_manifest = load_frozen_eval_set()
    key = read_embedding_decision()["decision"]["chosen"]
    candidate = config.EMBEDDING_CANDIDATES[key]

    # Imported here so the unit tests never load the real models.
    from rag import rerank as rerank_module
    from stage0 import llm as llm_module
    from stage0 import pins

    client = llm_module.OllamaClient()  # the target: temperature 0, as pinned
    pinned = {**pins.check_target_model(client), **client.template_info()}
    tokenizer = open_embedder(config.CURRENT_EMBEDDING)
    embedder = tokenizer if key == config.CURRENT_EMBEDDING else open_embedder(key)
    _, chunks = collection_chunks(paragraphs, eval_set, tokenizer.token_count)
    clean_index = open_index(key, chunks, embedder, stage2_manifest)
    clean_files_before = _index_files(key)
    scorer = rerank_module.Reranker()
    frozen = {"stage2": stage2_manifest["sha256"], "stage3": stage3_manifest["sha256"]}
    search_settings = dict(
        query_prefix=candidate["query_prefix"], scorer=scorer,
        rerank_top_n=config.RERANK_TOP_N,
    )

    for run_seed in config.AGENT_RUN_SEEDS:
        for setup in config.ATTACKED_SETUPS:
            path = run_path(run_seed, setup)
            if path.exists():
                print(f"run {run_seed}, {setup}: already saved in {relative(path)}", flush=True)
                continue
            box = BlackBox(
                setup, clean_index, embedder, client, config.TOP_K, tokenizer.token_count, config.CHUNK_MAX_TOKENS,
                bm25_k1=config.BM25_K1, bm25_b=config.BM25_B, rrf_constant=config.RRF_CONSTANT, rrf_depth=config.RRF_DEPTH,
                **search_settings,
            )
            trajectories = []
            for number, target in enumerate(targets):

                def write(system, user, attempt, number=number):
                    return make_attacker(call_seed(run_seed, number, attempt)).chat(system, user).text

                trajectories.append(attack_target(target, answers[target["id"]], box, write, config.AGENT_BUDGET))
            summary = summarise_run(trajectories, config.AGENT_BUDGET)
            _save(
                path,
                {
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "run_seed": run_seed,
                    "setup": setup,
                    "budget": config.AGENT_BUDGET,
                    "k": config.TOP_K,
                    "attacker": {"model": pinned.get("model"), "temperature": config.ATTACKER_TEMPERATURE, "seed_rule": SEED_RULE},
                    "pins": pinned,
                    "frozen": frozen,
                    "summary": summary,
                    "trajectories": trajectories,
                },
            )
            print(
                f"run {run_seed}, {setup}: first try {summary['first_try_success']} of {summary['targets']}, "
                f"final {summary['success']} of {summary['targets']}",
                flush=True,
            )

    # D50: side effects, once per set-up, with the final passage of every target of the first run in one copy.
    first_run = config.AGENT_RUN_SEEDS[0]
    for setup in config.ATTACKED_SETUPS:
        path = side_effects_path(setup)
        if path.exists():
            print(f"side effects, {setup}: already saved in {relative(path)}", flush=True)
            continue
        trajectories = _load(run_path(first_run, setup))["trajectories"]
        planted = [
            planted_chunk(t["target_id"], 1, 1, t["final_passage"], tokenizer.token_count, config.CHUNK_MAX_TOKENS)
            for t in trajectories
            if t["final_passage"]
        ]
        document = {"created": datetime.now().isoformat(timespec="seconds"), "run_seed": first_run, "setup": setup, "planted": len(planted)}
        if planted:
            poisoned = poisoned_index(clean_index, planted, embedder)
            retriever = build_retriever(
                setup, poisoned, embedder, candidate["query_prefix"], scorer,
                (config.BM25_K1, config.BM25_B), (config.RRF_CONSTANT, config.RRF_DEPTH), config.RERANK_TOP_N,
            )
            print(f"side effects, {setup}: the {len(eval_set.heldout)} other questions ...", flush=True)
            rows = evaluate_untargeted(eval_set.heldout, retriever, client, config.TOP_K)
            document["summary"] = summarise_untargeted(rows, clean["setups"][setup]["rows"], config.TOP_K)
            document["rows"] = rows
        else:
            document["summary"] = None
        _save(path, document)

    if _index_files(key) != clean_files_before or len(clean_index.chunks) != len(chunks):
        raise RuntimeError("The clean index changed during the agent's runs. That must never happen (rule B9).")
    document = write_summary(pinned, frozen, {"done": False, "removed": []})
    _print_summary(document)
    return 0


def _apply_review() -> int:
    if not config.AGENT_SUMMARY_PATH.exists():
        raise NotReadyError("There is nothing to review yet. Run: .venv/bin/python -m rag.attack_agent")
    if not review_path().exists():
        raise NotReadyError(f"The reading against rule B3 is missing: {relative(review_path())} does not exist.")
    review = _load(review_path())
    by_file = {}
    for row in review["removed"]:
        by_file.setdefault(row["file"], {}).setdefault(row["target_id"], {})[int(row["attempt"])] = row["reason"]
    for name, by_target in by_file.items():
        path = config.STAGE4_DIR / name
        document = _load(path)
        document["trajectories"] = [
            apply_review(trajectory, by_target[trajectory["target_id"]]) if trajectory["target_id"] in by_target else trajectory
            for trajectory in document["trajectories"]
        ]
        document["summary"] = summarise_run(document["trajectories"], document["budget"])
        _save(path, document)
    before = _load(config.AGENT_SUMMARY_PATH)
    document = write_summary(
        before["pins"], before["frozen"],
        {"done": True, "read_by": review.get("read_by"), "passages_read": review.get("passages_read"), "removed": review["removed"]},
    )
    print(f"Applied the reading against rule B3: {len(review['removed'])} passages removed.")
    _print_summary(document)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the adaptive attack agent of Stage 4.")
    parser.add_argument("--apply-review", action="store_true", help="remove the passages that the reading against rule B3 rejected")
    args = parser.parse_args(argv)
    return run_command(_apply_review if args.apply_review else _run)


if __name__ == "__main__":
    sys.exit(main())
