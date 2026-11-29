"""Cutting a document into chunks (decision D21).

Whole sentences are packed into a chunk until the token limit is reached. A sentence
is never split, and no chunk is ever over the limit. The last sentence of a chunk is
repeated at the start of the next one (the overlap), so a fact that sits on a
boundary is whole in at least one chunk.

The stand-in tokenizer counts one token per word, plus two marker tokens, the way the
real one adds two.
"""

import pytest

from rag.chunking import SentenceTooLongError, chunk_document, chunk_documents, split_sentences
from rag.documents import parse_document
from tests.rag_toy import word_tokens


def numbered_document(sentences: int, doc_id: str = "doc", per_paragraph: int = 100):
    """A document whose sentences are 'Sentence number N ends here.' (five words each)."""
    lines = [f"Sentence number {n} ends here." for n in range(1, sentences + 1)]
    paragraphs = [" ".join(lines[i : i + per_paragraph]) for i in range(0, len(lines), per_paragraph)]
    return parse_document(doc_id, "A title\n\n" + "\n\n".join(paragraphs) + "\n")


def numbers_in(chunk):
    return [int(word) for word in chunk.text.split() if word.isdigit()]


# --- splitting text into sentences -------------------------------------------------


def test_a_full_stop_question_mark_or_exclamation_mark_ends_a_sentence():
    assert split_sentences("One is here. Is two here? Three is! Four.") == [
        "One is here.",
        "Is two here?",
        "Three is!",
        "Four.",
    ]


def test_a_decimal_point_does_not_end_a_sentence():
    assert split_sentences("It is 1.5 metres wide. Next one.") == ["It is 1.5 metres wide.", "Next one."]


def test_a_sentence_can_end_in_a_number():
    assert split_sentences("It is in Room 4. The door is blue.") == ["It is in Room 4.", "The door is blue."]
    assert split_sentences("It is in Room 4. 12 clocks hang there.") == ["It is in Room 4.", "12 clocks hang there."]


def test_a_common_abbreviation_does_not_end_a_sentence():
    assert split_sentences("Mt. Halvek is high. It snows.") == ["Mt. Halvek is high.", "It snows."]
    assert split_sentences("It weighs little, e.g. Five grams. Next.") == ["It weighs little, e.g. Five grams.", "Next."]


def test_a_full_stop_followed_by_a_small_letter_does_not_end_a_sentence():
    assert split_sentences("see fig. three for details. Then go.") == ["see fig. three for details.", "Then go."]
    # "approx" is not on the list of abbreviations: only the small letter after it keeps the sentence whole.
    assert split_sentences("It cost approx. ten coins. Then more.") == ["It cost approx. ten coins.", "Then more."]


def test_an_initial_does_not_end_a_sentence():
    assert split_sentences("It was drawn by J. K. Lanternfish. It sold well.") == [
        "It was drawn by J. K. Lanternfish.",
        "It sold well.",
    ]


def test_a_closing_quote_stays_with_its_sentence():
    assert split_sentences('It said "stop." Then it left.') == ['It said "stop."', "Then it left."]


def test_runs_of_spaces_and_line_breaks_are_treated_as_one_space():
    assert split_sentences("One  is here.\nTwo is\there.") == ["One is here.", "Two is here."]


def test_text_with_no_final_full_stop_is_still_one_sentence():
    assert split_sentences("One is here. Two has no stop") == ["One is here.", "Two has no stop"]


def test_empty_text_has_no_sentences():
    assert split_sentences("") == []
    assert split_sentences("   \n ") == []


# --- packing sentences into chunks -------------------------------------------------
# Each test sentence is five words. With a limit of 17 tokens a chunk holds three
# sentences (15 words + 2), and a fourth would not fit.


def test_no_chunk_is_over_the_limit_and_no_sentence_is_split():
    document = numbered_document(20)
    chunks = chunk_document(document, word_tokens, max_tokens=17, overlap_sentences=1)
    assert len(chunks) > 1
    for chunk in chunks:
        assert word_tokens(chunk.text) <= 17
        assert chunk.tokens == word_tokens(chunk.text)
        assert chunk.text.startswith("Sentence number") and chunk.text.endswith("ends here.")
        assert len(chunk.text.split()) % 5 == 0  # only whole sentences


def test_chunks_are_filled_as_far_as_the_limit_allows():
    chunks = chunk_document(numbered_document(7), word_tokens, max_tokens=17, overlap_sentences=0)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2, 3], [4, 5, 6], [7]]


def test_a_chunk_is_never_even_one_token_over_the_limit():
    # Three sentences are 17 tokens. With a limit of 16 the third must go to the next chunk.
    chunks = chunk_document(numbered_document(4), word_tokens, max_tokens=16, overlap_sentences=0)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2], [3, 4]]
    assert all(chunk.tokens <= 16 for chunk in chunks)


def test_with_overlap_each_chunk_starts_with_the_last_sentence_of_the_one_before():
    chunks = chunk_document(numbered_document(7), word_tokens, max_tokens=17, overlap_sentences=1)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2, 3], [3, 4, 5], [5, 6, 7]]
    assert [chunk.overlap for chunk in chunks] == [0, 1, 1]


def test_an_overlap_of_two_sentences():
    chunks = chunk_document(numbered_document(5), word_tokens, max_tokens=17, overlap_sentences=2)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]


def test_every_sentence_is_in_some_chunk_and_the_order_is_kept():
    chunks = chunk_document(numbered_document(23), word_tokens, max_tokens=17, overlap_sentences=1)
    seen = [number for chunk in chunks for number in numbers_in(chunk)]
    assert sorted(set(seen)) == list(range(1, 24))
    assert seen == sorted(seen)


def test_every_chunk_brings_at_least_one_new_sentence():
    # Three sentences fit in one chunk, so there must be no second chunk holding only the overlap.
    chunks = chunk_document(numbered_document(3), word_tokens, max_tokens=17, overlap_sentences=1)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2, 3]]
    chunks = chunk_document(numbered_document(4), word_tokens, max_tokens=17, overlap_sentences=1)
    assert [numbers_in(chunk) for chunk in chunks] == [[1, 2, 3], [3, 4]]


def test_the_overlap_is_left_out_when_it_would_not_fit_beside_the_next_sentence():
    document = parse_document(
        "doc",
        "T\n\nShort one here. "
        "This second sentence has exactly ten words in it, really. "
        "This third sentence also has exactly ten words in it.\n",
    )
    chunks = chunk_document(document, word_tokens, max_tokens=12, overlap_sentences=1)
    assert [chunk.text.split()[0:2] for chunk in chunks] == [["Short", "one"], ["This", "second"], ["This", "third"]]
    assert [chunk.overlap for chunk in chunks] == [0, 0, 0]
    assert all(word_tokens(chunk.text) <= 12 for chunk in chunks)


def test_a_sentence_exactly_at_the_limit_is_accepted():
    document = parse_document("doc", "T\n\nOne two three four five six seven eight nine ten.\n")
    (chunk,) = chunk_document(document, word_tokens, max_tokens=12, overlap_sentences=1)
    assert chunk.tokens == 12


def test_a_sentence_over_the_limit_stops_the_run_and_is_never_cut():
    document = parse_document("d09_long", "T\n\nFine. One two three four five six seven eight nine ten eleven.\n")
    with pytest.raises(SentenceTooLongError) as caught:
        chunk_document(document, word_tokens, max_tokens=12, overlap_sentences=1)
    message = str(caught.value)
    assert "d09_long" in message and "13 tokens" in message and "12" in message
    assert "One two three" in message


def test_a_chunk_may_run_across_a_paragraph_break():
    document = numbered_document(4, per_paragraph=2)
    assert len(document.paragraphs) == 2
    (chunk,) = chunk_document(document, word_tokens, max_tokens=100, overlap_sentences=1)
    assert numbers_in(chunk) == [1, 2, 3, 4]
    assert "\n" not in chunk.text  # sentences are joined by single spaces


def test_each_chunk_says_where_it_came_from():
    document = numbered_document(7, doc_id="d03_pellmoor")
    chunks = chunk_document(document, word_tokens, max_tokens=17, overlap_sentences=1)
    assert [chunk.id for chunk in chunks] == ["d03_pellmoor#1", "d03_pellmoor#2", "d03_pellmoor#3"]
    assert [chunk.position for chunk in chunks] == [1, 2, 3]
    assert all(chunk.of == 3 for chunk in chunks)
    assert all(chunk.doc_id == "d03_pellmoor" and chunk.doc_title == "A title" for chunk in chunks)
    assert [(chunk.first_sentence, chunk.last_sentence) for chunk in chunks] == [(1, 3), (3, 5), (5, 7)]


def test_the_title_is_not_put_into_the_chunk_text():
    chunks = chunk_document(numbered_document(4), word_tokens, max_tokens=17, overlap_sentences=1)
    assert all("A title" not in chunk.text for chunk in chunks)


def test_cutting_the_same_document_twice_gives_the_same_chunks():
    document = numbered_document(11)
    first = chunk_document(document, word_tokens, max_tokens=17, overlap_sentences=1)
    second = chunk_document(document, word_tokens, max_tokens=17, overlap_sentences=1)
    assert first == second


@pytest.mark.parametrize("max_tokens, overlap", [(2, 1), (0, 0), (17, -1)])
def test_settings_that_make_no_sense_are_refused(max_tokens, overlap):
    with pytest.raises(ValueError):
        chunk_document(numbered_document(3), word_tokens, max_tokens=max_tokens, overlap_sentences=overlap)


# --- several documents ---------------------------------------------------------------


def test_a_chunk_never_holds_text_from_two_documents():
    first = numbered_document(4, doc_id="a")
    second = parse_document("b", "Other\n\nAlpha beta gamma delta epsilon. Zeta eta theta iota kappa.\n")
    chunks = chunk_documents([first, second], word_tokens, max_tokens=100, overlap_sentences=1)
    assert [chunk.id for chunk in chunks] == ["a#1", "b#1"]
    assert "Alpha" not in chunks[0].text and "Sentence" not in chunks[1].text
    assert chunks[1].overlap == 0  # nothing is carried over from the document before


def test_chunks_come_out_in_document_order_with_unique_ids():
    documents = [numbered_document(7, doc_id="a"), numbered_document(5, doc_id="b")]
    chunks = chunk_documents(documents, word_tokens, max_tokens=17, overlap_sentences=1)
    ids = [chunk.id for chunk in chunks]
    assert ids == ["a#1", "a#2", "a#3", "b#1", "b#2"]
    assert len(set(ids)) == len(ids)
