import pytest

from edt.ingest.chunker import make_chunks
from edt.ingest.clean import clean_text, strip_references
from edt.ingest.extract import ExtractionError, extract


def test_dehyphenation():
    assert clean_text("neu-\nral net", strip_references=False) == "neural net"


def test_single_newlines_joined_paragraphs_kept():
    out = clean_text("first line\nsecond line\n\n\n\nnew  para\x07graph", strip_references=False)
    assert out == "first line second line\n\nnew paragraph"


def test_strip_references_second_half_only():
    early = "Intro\nReferences\n" + "body text here. " * 50
    assert strip_references(early) == early
    late = "body text here. " * 50 + "\nReferences\n[1] Someone 2020."
    stripped = strip_references(late)
    assert "Someone" not in stripped and stripped.startswith("body text")


def test_strip_references_uses_last_heading():
    text = "body. " * 40 + "\nReferences\nnot really\n" + "more body. " * 10 + "\nREFERENCES\n[1] X."
    out = strip_references(text)
    assert "not really" in out and "[1] X." not in out


def test_extract_pdf_title_and_no_references(sample_pdf):
    doc = extract(sample_pdf)
    assert doc.title == "Sample Paper Title"
    assert doc.authors == "Alice Smith; Bob Jones"
    assert doc.file_type == "pdf" and doc.n_pages == 2
    assert "open-domain question answering" in doc.text
    assert "Smith2020" not in doc.text


def test_extract_pdf_title_falls_back_to_first_line(tmp_path):
    import fitz

    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Fallback Title Line\n" + "some body words " * 10, fontsize=11)
    pdf.save(tmp_path / "x.pdf")
    pdf.close()
    assert extract(tmp_path / "x.pdf").title == "Fallback Title Line"


def test_extract_scanned_pdf_raises(scanned_pdf):
    with pytest.raises(ExtractionError, match="Brak tekstu"):
        extract(scanned_pdf)


def test_extract_empty_txt_raises(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ExtractionError, match="Brak tekstu"):
        extract(p)


def test_extract_cp1252_txt(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_bytes(("Café résumé about retrieval models and named entity recognition. " * 2).encode("cp1252"))
    doc = extract(p)
    assert "Café résumé" in doc.text
    assert doc.title == "notes" and doc.file_type == "txt" and doc.n_pages is None


def test_extract_unsupported_type(tmp_path):
    p = tmp_path / "a.docx"
    p.write_bytes(b"x")
    with pytest.raises(ExtractionError, match="Nieobsługiwany"):
        extract(p)


def test_chunks_offsets_and_overlap():
    words = [f"w{i}" for i in range(450)]
    text = "  ".join(words[:10]) + "\n\n" + " ".join(words[10:])
    chunks = make_chunks(text, words=200, stride=150)
    assert len(chunks) == 3
    assert [c.idx for c in chunks] == [0, 1, 2]
    for c in chunks:
        assert c.text == text[c.start:c.end]
    assert chunks[1].text.split()[0] == "w150"
    assert chunks[0].text.split()[-1] == "w199"
    assert chunks[2].text.split()[-1] == "w449"


def test_short_text_single_chunk():
    chunks = make_chunks("just a few words here", words=200, stride=150)
    assert len(chunks) == 1 and chunks[0].text == "just a few words here"


def test_empty_text_no_chunks():
    assert make_chunks("   ") == []
