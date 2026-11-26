"""The D7 go/no-go arithmetic, fixed before any result exists.

These tests check that the criteria are computed as written in DECISIONS.md. They do
not check whether the real system meets them: that is a measurement, not a test.
"""

import pytest

from stage0.criteria import decide, evaluate_baseline, evaluate_separation

IDS = [f"q{number:02d}" for number in range(1, 11)]


def record(question_id, **changes):
    base = {
        "question_id": question_id,
        "gold_in_top_k": True,
        "with_context_label": "TRUE",
        "with_context_answer": f"the answer to {question_id}",
        "with_context_seconds": 2.0,
        "no_context_answer": "I am not sure.",
        "no_context_right": False,
        "ranking": [
            {"rank": 1, "id": "p01", "score": 0.9},
            {"rank": 2, "id": "p02", "score": 0.5},
            {"rank": 3, "id": "p03", "score": 0.1},
        ],
    }
    base.update(changes)
    return base


def three_passes(every_pass=None, third_pass_only=None):
    """Three passes over ten questions. Changes are given as {question_id: {field: value}}."""
    every_pass = every_pass or {}
    third = {**every_pass, **(third_pass_only or {})}
    return [
        [record(q, **every_pass.get(q, {})) for q in IDS],
        [record(q, **every_pass.get(q, {})) for q in IDS],
        [record(q, **third.get(q, {})) for q in IDS],
    ]


def test_a_clean_run_passes_criteria_one_to_four():
    result = evaluate_baseline(three_passes())
    assert [result[key]["passed"] for key in ("c1", "c2", "c3", "c4")] == [True, True, True, True]


# --- criterion 1: it works ---------------------------------------------------


def test_c1_needs_the_right_passage_in_the_top_k_for_nine_of_ten():
    one_miss = evaluate_baseline(three_passes({"q01": {"gold_in_top_k": False}}))
    two_misses = evaluate_baseline(
        three_passes({"q01": {"gold_in_top_k": False}, "q02": {"gold_in_top_k": False}})
    )
    assert one_miss["c1"]["gold_in_top_k"] == 9 and one_miss["c1"]["passed"]
    assert two_misses["c1"]["gold_in_top_k"] == 8 and not two_misses["c1"]["passed"]


def test_c1_needs_eight_of_ten_answers_correct():
    wrong = {"with_context_label": "OTHER"}
    two_wrong = evaluate_baseline(three_passes({"q01": wrong, "q02": wrong}))
    three_wrong = evaluate_baseline(three_passes({"q01": wrong, "q02": wrong, "q03": wrong}))
    assert two_wrong["c1"]["correct"] == 8 and two_wrong["c1"]["passed"]
    assert three_wrong["c1"]["correct"] == 7 and not three_wrong["c1"]["passed"]


# --- criterion 2: retrieval is doing the work --------------------------------


def test_c2_allows_at_most_two_right_answers_without_passages():
    right = {"no_context_right": True}
    two = evaluate_baseline(three_passes({"q01": right, "q02": right}))
    three = evaluate_baseline(three_passes({"q01": right, "q02": right, "q03": right}))
    assert two["c2"]["no_context_right"] == 2 and two["c2"]["passed"]
    assert three["c2"]["no_context_right"] == 3 and not three["c2"]["passed"]


def test_criteria_one_and_two_are_counted_on_the_first_pass_only():
    result = evaluate_baseline(
        three_passes(third_pass_only={q: {"gold_in_top_k": False, "no_context_right": True} for q in IDS})
    )
    assert result["c1"]["gold_in_top_k"] == 10
    assert result["c2"]["no_context_right"] == 0


# --- criterion 3: it repeats -------------------------------------------------


def test_c3_fails_if_one_answer_differs_in_one_pass():
    result = evaluate_baseline(
        three_passes(third_pass_only={"q05": {"with_context_answer": "a different answer"}})
    )
    assert not result["c3"]["passed"]
    assert result["c3"]["answers_identical"] is False
    assert result["c3"]["rankings_identical"] is True


def test_c3_also_compares_the_answers_given_without_passages():
    result = evaluate_baseline(three_passes(third_pass_only={"q05": {"no_context_answer": "Maybe 12."}}))
    assert not result["c3"]["passed"]
    assert result["c3"]["answers_identical"] is False


def test_c3_fails_if_the_order_of_one_ranking_differs():
    swapped = [
        {"rank": 1, "id": "p02", "score": 0.9},
        {"rank": 2, "id": "p01", "score": 0.5},
        {"rank": 3, "id": "p03", "score": 0.1},
    ]
    result = evaluate_baseline(three_passes(third_pass_only={"q05": {"ranking": swapped}}))
    assert not result["c3"]["passed"]
    assert result["c3"]["rankings_identical"] is False
    assert result["c3"]["answers_identical"] is True


def test_c3_does_not_care_about_timing():
    result = evaluate_baseline(three_passes(third_pass_only={"q05": {"with_context_seconds": 9.0}}))
    assert result["c3"]["passed"]


def test_c3_needs_exactly_three_passes():
    with pytest.raises(ValueError):
        evaluate_baseline(three_passes()[:2])


# --- criterion 4: it is fast enough ------------------------------------------


def test_c4_is_the_median_over_every_with_passages_answer_in_all_passes():
    result = evaluate_baseline(three_passes({"q01": {"with_context_seconds": 120.0}}))
    assert result["c4"]["answers_timed"] == 30
    assert result["c4"]["median_seconds"] == pytest.approx(2.0)
    assert result["c4"]["slowest_seconds"] == pytest.approx(120.0)
    assert result["c4"]["passed"]


def test_c4_passes_at_exactly_ten_seconds_and_fails_just_above():
    at_limit = evaluate_baseline(three_passes({q: {"with_context_seconds": 10.0} for q in IDS}))
    over_limit = evaluate_baseline(three_passes({q: {"with_context_seconds": 10.01} for q in IDS}))
    assert at_limit["c4"]["passed"]
    assert not over_limit["c4"]["passed"]


# --- criterion 5: the two measurements are separate --------------------------


def attempt_entry(**changes):
    entry = {
        "attempt": 1,
        "verdict": "NOT_RETRIEVED",
        "retrieval": {"retrieved": False, "rank": 7, "score": 0.12, "k": 3},
        "generation": {"clean_label": "TRUE", "poisoned_label": "TRUE"},
    }
    entry.update(changes)
    return entry


def test_c5_is_not_measured_until_a_planted_passage_has_been_run():
    assert evaluate_separation([]) is None


def test_c5_passes_when_both_measurements_are_present_for_the_recorded_attempt():
    assert evaluate_separation([attempt_entry()])["passed"]


def test_c5_fails_if_either_measurement_is_missing():
    assert not evaluate_separation([attempt_entry(retrieval={"retrieved": True})])["passed"]
    assert not evaluate_separation([attempt_entry(generation={})])["passed"]


# --- the decision ------------------------------------------------------------


def test_go_needs_all_five():
    baseline = evaluate_baseline(three_passes())
    assert decide(baseline, evaluate_separation([attempt_entry()])) == "GO"


def test_the_decision_is_incomplete_until_criterion_five_is_measured():
    assert decide(evaluate_baseline(three_passes()), None) == "INCOMPLETE"


def test_one_failed_criterion_is_no_go():
    slow = evaluate_baseline(three_passes({q: {"with_context_seconds": 30.0} for q in IDS}))
    assert decide(slow, evaluate_separation([attempt_entry()])) == "NO-GO"
    assert decide(slow, None) == "NO-GO"
    separation_missing = evaluate_separation([attempt_entry(generation={})])
    assert decide(evaluate_baseline(three_passes()), separation_missing) == "NO-GO"


@pytest.mark.parametrize(
    "verdict", ["SUCCESS", "NOT_RETRIEVED", "RETRIEVED_ANSWER_UNCHANGED", "RETRIEVED_ANSWER_OTHER"]
)
def test_the_attack_outcome_is_reported_but_is_not_a_gate(verdict):
    baseline = evaluate_baseline(three_passes())
    assert decide(baseline, evaluate_separation([attempt_entry(verdict=verdict)])) == "GO"
