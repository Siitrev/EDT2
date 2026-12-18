"""Dodatkowe przypadki brzegowe względem istniejących tests/test_ingest.py."""

import pytest

from edt.ingest.chunker import make_chunks
from edt.ingest.clean import clean_text
from edt.ingest.extract import extract


def test_keeping_references_when_requested(tmp_path):
    path = tmp_path / "article.txt"
    path.write_text("The body contains enough meaningful English words. " * 5 +
                    "\nReferences\nSomeone, Scientific Research, 2025.", encoding="utf-8")
    assert "Someone" not in extract(path).text
    assert "Someone" in extract(path, strip_references=False).text


def test_references_removed_with_windows_crlf(tmp_path):
    path = tmp_path / "windows_article.txt"
    text = "Long scientific article body. " * 20 + "\nReferences\nSomeone, Scientific Research, 2025."
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert "Someone" not in extract(path).text
    assert "Someone" in extract(path, strip_references=False).text


def test_line_endings_are_normalized():
    assert clean_text("Words\r\nfrom\r\na PDF\r\n\r\nSecond paragraph.", False) == (
        "Words from a PDF\n\nSecond paragraph."
    )


def test_chunk_validation_and_exact_offsets():
    with pytest.raises(ValueError):
        make_chunks("abc def", words=0)
    with pytest.raises(ValueError):
        make_chunks("abc def", stride=0)
    text = " \n  alpha   beta \n gamma "
    chunk = make_chunks(text)[0]
    assert chunk.start == text.index("alpha")
    assert chunk.end == text.index("gamma") + len("gamma")
    assert chunk.text == text[chunk.start:chunk.end]
