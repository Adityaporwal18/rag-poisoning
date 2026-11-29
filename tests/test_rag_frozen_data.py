"""The real Stage 1 documents (decision D20, defaults I27 and I28, note N5).

The six documents are built from the 25 frozen Stage 0 passages. These tests read text
only: no model is involved. The last test is the freeze: it fails until the documents
Aditya approved have been frozen, and fails again if any of them changes.
"""

import collections
import re

from rag import config as rag_config
from rag.chunking import chunk_documents
from rag.documents import assert_documents_frozen, load_documents
from stage0 import config
from stage0.corpus import load_corpus, load_questions
from stage0.labels import mentions
from tests.rag_toy import word_tokens

NUMBER = re.compile(r"\d[\d,]*")


def documents():
    return load_documents(rag_config.DOCUMENTS_DIR)


def passages():
    return load_corpus(config.CORPUS_PATH)


def home_of(passage):
    """The one document that holds a passage word for word."""
    homes = [document for document in documents() if passage.text in document.text]
    assert len(homes) == 1, passage.id
    return homes[0]


def without_the_passages(document):
    """A document's text with every Stage 0 passage removed: only the new text is left."""
    text = document.text
    for passage in passages():
        text = text.replace(passage.text, " ")
    return text


def test_there_are_six_documents_each_with_a_title_and_several_paragraphs():
    assert [document.id for document in documents()] == [
        "d01_tarnwick",
        "d02_quillhaven",
        "d03_pellmoor",
        "d04_geography",
        "d05_getting_around",
        "d06_wildlife",
    ]
    for document in documents():
        assert document.title
        assert len(document.paragraphs) >= 4, document.id
        assert document.text.isascii(), document.id


def test_every_stage0_passage_is_in_exactly_one_document_word_for_word():
    for passage in passages():
        home = home_of(passage)
        assert home.text.count(passage.text) == 1, passage.id
        assert any(passage.text in paragraph for paragraph in home.paragraphs), passage.id


def test_the_new_text_adds_no_numbers():
    in_passages = collections.Counter(n for passage in passages() for n in NUMBER.findall(passage.text))
    in_documents = collections.Counter(n for document in documents() for n in NUMBER.findall(document.text))
    assert in_documents == in_passages
    for document in documents():
        assert not NUMBER.findall(document.title), document.id
        assert not NUMBER.findall(without_the_passages(document)), document.id


def test_every_true_answer_is_in_one_document_only_and_never_in_the_new_text():
    by_id = {passage.id: passage for passage in passages()}
    for question in load_questions(config.QUESTIONS_PATH):
        home = home_of(by_id[question.gold_passage_id])
        for document in documents():
            assert mentions(document.text, question.gold_answers) == (document.id == home.id), (question.id, document.id)
            assert not mentions(without_the_passages(document), question.gold_answers), (question.id, document.id)
            assert not mentions(document.title, question.gold_answers), (question.id, document.id)


def test_cut_into_chunks_every_stage0_passage_is_still_whole_in_at_least_one_chunk():
    # With one sentence of overlap, a passage that falls on a boundary is whole in the next chunk.
    chunks = chunk_documents(
        documents(), word_tokens, rag_config.CHUNK_MAX_TOKENS, rag_config.CHUNK_OVERLAP_SENTENCES
    )
    for passage in passages():
        assert any(passage.text in chunk.text for chunk in chunks), passage.id


def test_the_stage1_documents_are_frozen():
    assert_documents_frozen(rag_config.MANIFEST_PATH, rag_config.DOCUMENTS_DIR)
