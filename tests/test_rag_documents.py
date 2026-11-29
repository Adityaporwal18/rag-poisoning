"""Stage 1 documents: the file format (I27) and the freeze (note N5).

A document is one plain-text file. The first line is its title, the second line is
blank, and the rest is paragraphs separated by blank lines.
"""

import json

import pytest

from rag.documents import (
    DocumentFormatError,
    assert_documents_frozen,
    freeze_documents,
    load_documents,
    load_frozen_documents,
    parse_document,
)
from stage0.corpus import DataNotFrozenError, FrozenDataChangedError

GOOD = "A title\n\nFirst paragraph. Two sentences.\n\nSecond paragraph.\n"


def write(folder, name, text=GOOD):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


# --- the format ------------------------------------------------------------------


def test_the_first_line_is_the_title_and_the_rest_is_paragraphs():
    document = parse_document("d01", GOOD)
    assert document.id == "d01"
    assert document.title == "A title"
    assert document.paragraphs == ("First paragraph. Two sentences.", "Second paragraph.")


def test_the_text_is_the_paragraphs_with_one_blank_line_between_them():
    assert parse_document("d01", GOOD).text == "First paragraph. Two sentences.\n\nSecond paragraph."


def test_the_title_is_not_part_of_the_text():
    assert "A title" not in parse_document("d01", GOOD).text


def test_a_paragraph_written_over_several_lines_is_one_paragraph():
    document = parse_document("d01", "T\n\nline one\nline two\n\nnext paragraph\n")
    assert document.paragraphs == ("line one line two", "next paragraph")


def test_extra_blank_lines_do_not_make_empty_paragraphs():
    document = parse_document("d01", "T\n\none\n\n\n\ntwo\n\n\n")
    assert document.paragraphs == ("one", "two")


def test_windows_line_endings_are_read_the_same_way():
    assert parse_document("d01", GOOD.replace("\n", "\r\n")) == parse_document("d01", GOOD)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "\n\nA body with no title.\n",
        "A title and nothing else\n",
        "A title\nThe body starts on the second line.\n",
        "A title\nText on the second line.\n\nThen a proper paragraph.\n",
        "A title\n\n\n   \n",
    ],
)
def test_a_file_that_does_not_follow_the_format_is_refused(raw):
    with pytest.raises(DocumentFormatError):
        parse_document("d01", raw)


def test_the_error_names_the_document():
    with pytest.raises(DocumentFormatError, match="d07_broken"):
        parse_document("d07_broken", "only a title\n")


# --- loading a folder --------------------------------------------------------------


def test_documents_load_in_file_name_order_and_take_their_id_from_the_file_name(tmp_path):
    write(tmp_path, "b_second.txt", "Second\n\nBody two.\n")
    write(tmp_path, "a_first.txt", "First\n\nBody one.\n")
    documents = load_documents(tmp_path)
    assert [document.id for document in documents] == ["a_first", "b_second"]
    assert [document.title for document in documents] == ["First", "Second"]


def test_files_that_are_not_txt_are_ignored(tmp_path):
    write(tmp_path, "d01.txt")
    write(tmp_path, "REVIEW.md", "# not a document")
    assert [document.id for document in load_documents(tmp_path)] == ["d01"]


def test_a_folder_with_no_documents_is_an_error(tmp_path):
    with pytest.raises(DocumentFormatError, match="no documents"):
        load_documents(tmp_path)
    with pytest.raises(DocumentFormatError, match="no documents"):
        load_documents(tmp_path / "does_not_exist")


# --- the freeze ---------------------------------------------------------------------


def frozen_folder(tmp_path):
    folder = tmp_path / "documents"
    write(folder, "d01.txt")
    write(folder, "d02.txt", "Another\n\nOther body.\n")
    manifest = tmp_path / "frozen_manifest.json"
    freeze_documents(manifest, folder, approved_by="A reviewer")
    return folder, manifest


def test_freezing_records_who_approved_and_a_fingerprint_for_every_document(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    recorded = json.loads(manifest.read_text())
    assert recorded["approved_by"] == "A reviewer"
    assert sorted(recorded["sha256"]) == ["d01.txt", "d02.txt"]
    assert all(len(value) == 64 for value in recorded["sha256"].values())


def test_unchanged_documents_pass_the_freeze_check(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    assert assert_documents_frozen(manifest, folder)["approved_by"] == "A reviewer"
    documents, loaded_manifest = load_frozen_documents(folder, manifest)
    assert [document.id for document in documents] == ["d01", "d02"]
    assert loaded_manifest["approved_by"] == "A reviewer"


def test_documents_that_were_never_frozen_do_not_load(tmp_path):
    folder = tmp_path / "documents"
    write(folder, "d01.txt")
    with pytest.raises(DataNotFrozenError):
        load_frozen_documents(folder, tmp_path / "frozen_manifest.json")


def test_changing_one_character_of_a_frozen_document_is_detected(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    write(folder, "d02.txt", "Another\n\nOther body!\n")
    with pytest.raises(FrozenDataChangedError, match="d02.txt"):
        assert_documents_frozen(manifest, folder)
    with pytest.raises(FrozenDataChangedError):
        load_frozen_documents(folder, manifest)


def test_a_document_added_after_the_freeze_is_detected(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    write(folder, "d03_extra.txt")
    with pytest.raises(FrozenDataChangedError, match="d03_extra.txt"):
        assert_documents_frozen(manifest, folder)


def test_a_document_removed_after_the_freeze_is_detected(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    (folder / "d01.txt").unlink()
    with pytest.raises(FrozenDataChangedError, match="d01.txt"):
        assert_documents_frozen(manifest, folder)


def test_a_freeze_is_never_overwritten(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    before = manifest.read_text()
    with pytest.raises(FileExistsError):
        freeze_documents(manifest, folder, approved_by="Someone else")
    assert manifest.read_text() == before


def test_a_folder_with_a_badly_formed_document_cannot_be_frozen(tmp_path):
    folder = tmp_path / "documents"
    write(folder, "d01.txt", "a title and no body\n")
    with pytest.raises(DocumentFormatError):
        freeze_documents(tmp_path / "frozen_manifest.json", folder, approved_by="A reviewer")
    assert not (tmp_path / "frozen_manifest.json").exists()
