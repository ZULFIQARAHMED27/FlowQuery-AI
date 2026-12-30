import io
import os

import pytest
from docx import Document as WordDocument
from PyPDF2 import PdfWriter

import retrieval


def upload(name, data):
    """Mimic Streamlit's uploaded file: bytes with a name."""
    file = io.BytesIO(data)
    file.name = name
    return file


def text_of(chunks):
    return "\n".join(chunk.page_content for chunk in chunks)


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("product_manual.docx", "IntelliNote"),
        ("company_profile.pdf", "FlowQuery"),
        ("terms_and_conditions.txt", "14 days"),
        ("techcorp_handbook.json", "TechCorp"),
    ],
)
def test_every_sample_document_can_be_read(samples, filename, expected):
    with open(os.path.join(samples, filename), "rb") as f:
        assert expected in text_of(retrieval.process_file(f))


def test_word_tables_are_read_in_document_order():
    doc = WordDocument()
    doc.add_paragraph("Before the table")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Battery life"
    table.cell(0, 1).text = "12 hours"
    doc.add_paragraph("After the table")
    data = io.BytesIO()
    doc.save(data)

    text = text_of(retrieval.process_file(upload("spec.docx", data.getvalue())))

    assert "Battery life | 12 hours" in text
    assert text.index("Before") < text.index("Battery") < text.index("After")


def test_file_extension_is_not_case_sensitive(samples):
    with open(os.path.join(samples, "company_profile.pdf"), "rb") as f:
        chunks = retrieval.process_file(upload("PROFILE.PDF", f.read()))
    assert "FlowQuery" in text_of(chunks)


def test_file_can_be_read_again_after_a_streamlit_rerun():
    file = upload("notes.txt", b"Refunds within 14 days")
    retrieval.process_file(file)
    assert "14 days" in text_of(retrieval.process_file(file))


def blank_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    data = io.BytesIO()
    writer.write(data)
    return data.getvalue()


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("empty.txt", b"", "No text found"),
        ("spaces.txt", b"  \n\n ", "No text found"),
        ("scan.pdf", blank_pdf(), "scanned"),
        ("broken.docx", b"not a word file", "Could not read"),
        ("broken.pdf", b"not a pdf", "Could not read"),
        ("binary.txt", b"\xff\xfe\x00\x81", "UTF-8"),
    ],
)
def test_unreadable_files_give_a_clear_error(name, data, message):
    with pytest.raises(retrieval.DocumentError, match=message):
        retrieval.process_file(upload(name, data))


def test_failed_upload_keeps_the_existing_index(tmp_path):
    index = tmp_path / "my_index"
    good, empty = tmp_path / "good.txt", tmp_path / "empty.txt"
    good.write_text("Refunds within 14 days")
    empty.write_text("")

    assert retrieval.process_documents(str(good), str(index), retrieval.embedding_model)
    before = (tmp_path / "my_index.pkl").read_bytes()
    with pytest.raises(retrieval.DocumentError):
        retrieval.process_documents(str(empty), str(index), retrieval.embedding_model)

    assert (tmp_path / "my_index.pkl").read_bytes() == before
