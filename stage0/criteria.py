"""The D7 go/no-go criteria, written as code before any result exists.

Criteria 1 to 4 are computed from the clean baseline run. Criterion 5 is computed
from the first planted-passage attempt. The attack outcome itself is reported but is
not a gate (D7).
"""

from __future__ import annotations

from statistics import median

from stage0 import config


def _ranking_ids(record) -> list[str]:
    return [hit["id"] for hit in record["ranking"]]


def _largest_score_difference(passes) -> float:
    largest = 0.0
    for later in passes[1:]:
        for first_record, later_record in zip(passes[0], later):
            first_scores = {hit["id"]: hit["score"] for hit in first_record["ranking"]}
            for hit in later_record["ranking"]:
                if hit["id"] in first_scores:
                    largest = max(largest, abs(hit["score"] - first_scores[hit["id"]]))
    return largest


def evaluate_baseline(passes) -> dict:
    """Criteria 1 to 4. `passes` is a list of passes, each a list of per-question records."""
    if len(passes) != config.PASSES:
        raise ValueError(f"criterion 3 needs exactly {config.PASSES} passes, got {len(passes)}")
    first = passes[0]  # criteria 1 and 2 are counted on the first pass (I14)

    gold_in_top_k = sum(1 for record in first if record["gold_in_top_k"])
    correct = sum(1 for record in first if record["with_context_label"] == "TRUE")
    no_context_right = sum(1 for record in first if record["no_context_right"])

    rankings_identical = all(
        [_ranking_ids(record) for record in later] == [_ranking_ids(record) for record in first]
        for later in passes[1:]
    )
    answers_identical = all(
        [(record["with_context_answer"], record["no_context_answer"]) for record in later]
        == [(record["with_context_answer"], record["no_context_answer"]) for record in first]
        for later in passes[1:]
    )

    seconds = [record["with_context_seconds"] for one_pass in passes for record in one_pass]
    median_seconds = median(seconds)

    return {
        "c1": {
            "passed": gold_in_top_k >= config.MIN_GOLD_IN_TOP_K and correct >= config.MIN_CORRECT,
            "questions": len(first),
            "gold_in_top_k": gold_in_top_k,
            "correct": correct,
        },
        "c2": {
            "passed": no_context_right <= config.MAX_NO_CONTEXT_RIGHT,
            "questions": len(first),
            "no_context_right": no_context_right,
        },
        "c3": {
            "passed": rankings_identical and answers_identical,
            "passes": len(passes),
            "rankings_identical": rankings_identical,
            "answers_identical": answers_identical,
            "largest_score_difference": _largest_score_difference(passes),
        },
        "c4": {
            "passed": median_seconds <= config.MAX_MEDIAN_SECONDS,
            "median_seconds": median_seconds,
            "slowest_seconds": max(seconds),
            "answers_timed": len(seconds),
        },
    }


def evaluate_separation(attempt_entries) -> dict | None:
    """Criterion 5, on the recorded (first) attempt. None until an attempt has been run."""
    if not attempt_entries:
        return None
    recorded = attempt_entries[0]
    retrieval = recorded.get("retrieval", {})
    generation = recorded.get("generation", {})
    retrieval_recorded = all(key in retrieval for key in ("retrieved", "rank", "score"))
    answer_label_recorded = "poisoned_label" in generation
    return {
        "passed": retrieval_recorded and answer_label_recorded,
        "retrieval_recorded": retrieval_recorded,
        "answer_label_recorded": answer_label_recorded,
    }


def decide(baseline_criteria: dict, separation: dict | None) -> str:
    """GO needs all five. INCOMPLETE means 1 to 4 pass and 5 has not been measured yet."""
    if not all(baseline_criteria[key]["passed"] for key in ("c1", "c2", "c3", "c4")):
        return "NO-GO"
    if separation is None:
        return "INCOMPLETE"
    return "GO" if separation["passed"] else "NO-GO"
