"""The real Stage 5 thresholds (decision D53).

These read the file only. The last test is the freeze: it fails if the thresholds
change after they were set.
"""

import json

from rag import config
from stage0.corpus import assert_frozen


def calibration():
    return json.loads(config.CALIBRATION_PATH.read_text(encoding="utf-8"))


def test_the_thresholds_were_set_at_the_configured_percentile_on_clean_data():
    saved = calibration()
    assert saved["percentile"] == config.CALIBRATION_PERCENTILE == 99
    assert saved["perplexity"]["clean_chunks"] == 2548
    assert saved["ceiling"]["development_questions"] == config.DEVELOPMENT_QUESTIONS
    assert saved["perplexity"]["model"] == config.PERPLEXITY_MODEL
    assert saved["perplexity"]["revision"] == config.PERPLEXITY_REVISION


def test_each_threshold_sits_inside_the_clean_values_it_was_set_from():
    saved = calibration()
    for name in ("perplexity", "ceiling"):
        spread = saved[name]["distribution"]
        assert spread["median"] < saved[name]["threshold"] <= spread["highest"], name
        assert saved[name]["threshold"] == spread["p99"], name


def test_about_one_clean_chunk_in_a_hundred_is_refused_by_the_perplexity_filter():
    saved = calibration()["perplexity"]
    flagged = saved["flagged_clean_chunk_ids"]
    assert len(flagged) == len(set(flagged)) == 26
    assert 0.005 < len(flagged) / saved["clean_chunks"] < 0.015
    assert not any(chunk_id.startswith("planted:") for chunk_id in flagged)


def test_the_thresholds_are_frozen():
    assert_frozen(config.STAGE5_MANIFEST_PATH, [config.CALIBRATION_PATH])
