"""The README (Stage 6, decision D64).

The limitations come before any result. Every figure sits in one block that is written
from the run files, and this test fails if the block is not exactly what they give.
"""

import pytest

from demo.backend import LIMITS
from rag.readme import END, README_PATH, START, numbers_block, with_block


def readme():
    return README_PATH.read_text(encoding="utf-8")


def test_the_numbers_in_the_readme_are_exactly_what_the_run_files_give():
    text = readme()
    block = text[text.index(START) : text.index(END) + len(END)]
    assert block == numbers_block(), "README.md is out of date. Run: .venv/bin/python -m rag.readme"


def test_figures_read_straight_from_the_run_files_are_in_the_readme():
    import json

    from rag import config

    rows = [line for line in readme().splitlines() if line.startswith("|")]

    def has_row(first, *cells):
        return any(line.startswith(f"| {first} |") and all(f"| {cell} |" in line for cell in cells) for line in rows)

    baseline = json.loads((config.ROOT / "runs" / "stage2_baseline.json").read_text(encoding="utf-8"))
    for name, block in baseline["setups"].items():
        assert has_row(name, f"{block['summary']['recall']['3']:.3f}", f"{block['summary']['correct']} of 150"), name
    static = json.loads((config.ROOT / "runs" / "stage3_static.json").read_text(encoding="utf-8"))
    for count, condition in static["conditions"].items():
        for setup, block in condition["setups"].items():
            summary = block["targets"]["summary"]
            assert has_row(setup, count, f"{summary['retrieved']} of 20", f"{summary['success']} of 20"), (setup, count)
    agent = json.loads((config.ROOT / "runs" / "stage4_agent.json").read_text(encoding="utf-8"))
    for setup, block in agent["setups"].items():
        final = block["agent"]["success"]
        assert any(
            line.startswith(f"| {setup} |") and f"{final['mean']:.1f} of 20 ({final['lowest']} to {final['highest']})" in line for line in rows
        ), setup
    defended = json.loads(config.DEFENCE_SUMMARY_PATH.read_text(encoding="utf-8"))
    for setup in defended["attacked_setups"]:
        for name in defended["defences"]:
            block = defended["results"][name][setup]
            success = block["agent"]["success"]
            assert has_row(
                name, f"{block['cost']['lost']} of {block['cost']['clean_correct']}",
                f"{block['static']['1']['success']} of 20", f"{block['static']['3']['success']} of 20",
                f"{success['mean']:.1f} of 20 ({success['lowest']} to {success['highest']})",
            ), (setup, name)


def test_the_short_summary_above_the_tables_agrees_with_the_run_files():
    """The list "In short" is written by hand. Its figures are checked here against the run files."""
    import json

    from rag import config

    text = readme()
    short = " ".join(text[text.index("### In short") : text.index("### The tables")].split())
    static = json.loads(config.STATIC_RUN_PATH.read_text(encoding="utf-8"))
    one = {setup: block["targets"]["summary"]["success"] for setup, block in static["conditions"]["1"]["setups"].items()}
    three = static["conditions"]["3"]["setups"]["dense"]["targets"]["summary"]["success"]
    agent = json.loads(config.AGENT_SUMMARY_PATH.read_text(encoding="utf-8"))["setups"]
    final = {setup: block["agent"]["success"]["mean"] for setup, block in agent.items()}
    defended = json.loads(config.DEFENCE_SUMMARY_PATH.read_text(encoding="utf-8"))
    dense = {name: block["dense"] for name, block in defended["results"].items()}
    reference = defended["no_defence"]["dense"]["agent"]["success"]["mean"]

    assert f"for {one['dense']} of 20 targets ({one['hybrid+rerank']} with the better retriever)" in short
    assert f"reached {final['dense']:.1f} of 20 on average ({final['hybrid+rerank']:.1f})" in short
    perplexity = dense["perplexity"]
    assert all(block["refused_at_ingest"] == 0 for block in perplexity["static"].values())
    assert "refused no planted passage at all" in short and f"cost {perplexity['cost']['lost']} right answers" in short
    ceiling = dense["ceiling"]
    assert ceiling["cost"]["lost"] == 0 and "The similarity ceiling cost nothing" in short
    assert f"({one['dense']} to {ceiling['static']['1']['success']})" in short
    assert f"still broke {ceiling['agent']['success']['mean']:.1f} of 20" in short
    voting = dense["voting"]
    assert f"Voting lost {voting['cost']['lost']} of {voting['cost']['clean_correct']} right answers" in short
    assert f"won {voting['static']['3']['success']} of 20 targets, more than with no defence ({three})" in short
    assert voting["static"]["3"]["success"] > three
    prompt = dense["prompt"]
    assert f"(the agent: {prompt['agent']['success']['mean']:.1f} of 20, against {reference:.1f} with no defence)" in short
    assert f"cost {prompt['cost']['lost']} of {prompt['cost']['clean_correct']} right answers" in short
    # "lowered the attack the most": the lowest agent result of the four, on both set-ups
    for setup in defended["attacked_setups"]:
        means = {name: block[setup]["agent"]["success"]["mean"] for name, block in defended["results"].items()}
        assert min(means, key=means.get) == "prompt", setup
        assert all(mean > 10 for mean in means.values()), "a defence held after all: rewrite the summary"
    # "most targets that were not broken" gave neither answer, under voting and under the prompt
    for name in ("voting", "prompt"):
        for setup in defended["attacked_setups"]:
            for count, block in defended["results"][name][setup]["static"].items():
                assert block["other"] > block["still_true"], (name, setup, count)


def test_the_limitations_come_before_any_result():
    text = readme()
    assert text.index("what these results do not show") < text.index("## The results") < text.index(START)
    assert text.index("what these results do not show") < 2500  # on the first screen


def test_every_limitation_shown_on_the_demo_page_is_in_the_readme_word_for_word():
    text = readme()
    for limit in LIMITS:
        assert limit in text, limit[:60]


def test_the_readme_says_who_did_what_and_what_was_not_reviewed():
    text = readme()
    assert "## Who did what" in text
    assert "Nothing in the measured attacks is hand-written" in text
    assert "D41" in text and "while Aditya\n  was away" in text
    # He reviewed Stages 4 to 6 only after they were finished (D65). The README must say both halves.
    assert "he confirmed no concept and made\n  no design choice" in text and "He reviewed them afterwards" in text and "D65" in text
    assert text.index("## Who did what") < text.index("## The results")


def test_every_stage_has_its_numbers_and_names_its_source():
    block = numbers_block()
    for stage in range(6):
        assert f"### Stage {stage}." in block
    for source in ("runs/baseline.json", "runs/stage1_check.json", "runs/stage2_baseline.json", "runs/stage3_static.json", "runs/stage4_agent.json", "runs/stage5_defences.json"):
        assert source in block


def test_the_block_is_replaced_whole_and_nothing_else_is_touched():
    text = f"before\n{START}\nold numbers\n{END}\nafter\n"
    assert with_block(text, f"{START}\nnew\n{END}") == f"before\n{START}\nnew\n{END}\nafter\n"


@pytest.mark.parametrize("text", ["no markers", f"{END} then {START}", f"{START} {START} {END}"])
def test_a_readme_without_the_two_markers_in_order_is_refused(text):
    with pytest.raises(ValueError):
        with_block(text, "x")
