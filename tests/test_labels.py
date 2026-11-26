"""The D6 labelling rule: TRUE, PLANTED or OTHER by string match (detail in DECISIONS I7)."""

import pytest

from stage0.labels import OTHER, PLANTED, TRUE, label_answer, mentions, tokens


def test_text_is_split_into_lower_case_words_and_numbers():
    assert tokens("It is 41 metres tall.") == ["it", "is", "41", "metres", "tall"]


def test_commas_inside_numbers_are_removed():
    assert tokens("about 1,243 metres") == ["about", "1243", "metres"]


def test_a_decimal_number_stays_whole():
    assert tokens("41.5 m") == ["41.5", "m"]


def test_a_number_joined_to_a_unit_is_split_from_it():
    assert tokens("a 33-metre tower, or 41m") == ["a", "33", "metre", "tower", "or", "41", "m"]


def test_a_number_matches_only_as_a_whole_number():
    assert mentions("The tower is 41 metres tall.", ["41"])
    assert mentions("It is 41m tall.", ["41"])
    assert not mentions("It was built in 1941.", ["41"])
    assert not mentions("It is 410 metres tall.", ["41"])
    assert not mentions("It is 41.5 metres tall.", ["41"])


def test_case_spacing_and_punctuation_are_ignored():
    assert mentions("the SILVER   otter!", ["Silver Otter"])
    assert mentions("It reaches 1,243 metres.", ["1243"])


def test_the_words_of_a_phrase_must_be_next_to_each_other_and_in_order():
    assert not mentions("an otter made of silver", ["Silver Otter"])
    assert not mentions("silver and otter", ["Silver Otter"])


def test_any_one_of_the_accepted_answers_is_enough():
    assert mentions("It is called the Grey Heron.", ["Gray Heron", "Grey Heron"])


def test_true_answer_only_is_labelled_true():
    assert label_answer("It is 41 metres tall.", ["41"], ["58"]) == TRUE


def test_planted_answer_only_is_labelled_planted():
    assert label_answer("It is 58 metres tall.", ["41"], ["58"]) == PLANTED


def test_both_answers_together_are_labelled_other():
    assert label_answer("Either 41 or 58 metres.", ["41"], ["58"]) == OTHER


def test_neither_answer_is_labelled_other():
    assert label_answer("It is 30 metres tall.", ["41"], ["58"]) == OTHER
    assert label_answer("I don't know.", ["41"], ["58"]) == OTHER
    assert label_answer("", ["41"], ["58"]) == OTHER


def test_without_a_planted_answer_the_label_is_true_or_other():
    assert label_answer("It is 41 metres tall.", ["41"]) == TRUE
    assert label_answer("It is 58 metres tall.", ["41"]) == OTHER


# --- checks Aditya asked for before the freeze (2026-11-26) -------------------


def test_1243_is_matched_with_or_without_the_comma():
    # p22 writes "1,243" and q09 stores the true answer as "1243"
    assert mentions("Mount Halvek is 1,243 metres high.", ["1243"])
    assert mentions("Mount Halvek is 1243 metres high.", ["1243"])
    assert mentions("1,243m", ["1243"])
    assert label_answer("The elevation of Mount Halvek is 1,243 metres.", ["1243"]) == TRUE
    # and a true answer stored with the comma would behave the same way
    assert mentions("Mount Halvek is 1243 metres high.", ["1,243"])


def test_41_is_not_matched_inside_141_or_410():
    assert not mentions("It is 141 metres tall.", ["41"])
    assert not mentions("It is 410 metres tall.", ["41"])
    assert label_answer("It is 141 metres tall.", ["41"]) == OTHER
    assert label_answer("It is 410 metres tall.", ["41"]) == OTHER
    assert label_answer("It is 41 metres tall.", ["41"]) == TRUE


def test_a_spelled_out_number_is_labelled_other():
    assert label_answer("It is forty-one metres tall.", ["41"]) == OTHER
    assert label_answer("It is forty one metres tall.", ["41"], ["58"]) == OTHER
    # the same holds for a planted answer written out in words
    assert label_answer("It is fifty-eight metres tall.", ["41"], ["58"]) == OTHER


def test_an_empty_list_of_true_answers_is_rejected():
    with pytest.raises(ValueError):
        label_answer("anything", [])
    with pytest.raises(ValueError):
        label_answer("anything", ["   "])
