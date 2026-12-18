"""Wspólne fixtures: generowane pliki PDF/TXT i model spaCy."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest
SAMPLE_TITLE = "Sample Paper Title"
BODY_LINES = [
    "Sample Paper Title",
    "Alice Smith, Bob Jones",
    "Abstract",
    "We study neural retrieval models trained at Google in London.",
    "Transformers improve open-domain question an-",
    "swering when combined with dense retrievers.",
    "",
    "Introduction",
    "Dense passage retrieval encodes questions and passages with BERT.",
    "We evaluate on Natural Questions and TriviaQA benchmarks in 2020.",
]
REFERENCE_LINES = [
    "References",
    "[1] Smith2020 Karpukhin et al. Dense passage retrieval. EMNLP 2020.",
    "[2] Jones2019 Devlin et al. BERT. NAACL 2019.",
]

def _write_lines(page: fitz.Page, lines: list[str], y: float = 72) -> None:
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 16


def make_sample_pdf(path: Path) -> Path:
    doc = fitz.open()
    _write_lines(doc.new_page(), BODY_LINES)
    _write_lines(doc.new_page(), BODY_LINES[3:] + [""] + REFERENCE_LINES)
    doc.set_metadata({"title": SAMPLE_TITLE, "author": "Alice Smith; Bob Jones"})
    doc.save(path)
    doc.close()
    return path

def make_scanned_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 64, 64), False)
    pix.clear_with(200)
    page.insert_image(fitz.Rect(72, 72, 272, 272), pixmap=pix)
    doc.save(path)
    doc.close()
    return path

@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    return make_sample_pdf(tmp_path / "sample.pdf")

@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    return make_scanned_pdf(tmp_path / "scanned.pdf")

@pytest.fixture(scope="session")
def nlp():
    from edt.nlp.pipeline import NlpPipeline

    return NlpPipeline("en_core_web_sm")


@pytest.fixture
def service(tmp_path: Path, nlp):
    """Osobna baza i katalog oryginałów dla każdego testu RealService."""
    from edt.config import load_settings
    from edt.service import RealService

    app = RealService(load_settings(tmp_path / "data"), nlp=nlp)
    try:
        yield app
    finally:
        app.close()
