"""Wspólne fixtures: generowane pliki PDF/TXT i model spaCy."""

from __future__ import annotations

from pathlib import Path
import hashlib
import re

import numpy as np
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

    import spacy
    from spacy.language import Language
    if "task7_test_lemma" not in Language.factories:
        @Language.component("task7_test_lemma")
        def lemmatize(doc):
            for tok in doc:
                low = tok.text.lower()
                tok.lemma_ = {"networks": "network", "trained": "train", "were": "be", "states": "states"}.get(low, low)
            return doc
    model = spacy.blank("en")
    model.add_pipe("task7_test_lemma", first=True)
    ruler = model.add_pipe("entity_ruler")
    ruler.add_patterns([
        {"label": "ORG", "pattern": "Google"},
        {"label": "GPE", "pattern": "London"},
        {"label": "PERSON", "pattern": "Alice Smith"},
        {"label": "ORG", "pattern": "BERT"},
    ])
    pipeline = NlpPipeline("synthetic")
    pipeline._nlp = model
    return pipeline


@pytest.fixture
def service(tmp_path: Path, nlp):
    """Osobna baza i katalog oryginałów dla każdego testu RealService."""
    from edt.config import load_settings
    from edt.service import RealService

    app = RealService(load_settings(tmp_path / "data"), nlp=nlp, embedder=FakeEmbedder())
    try:
        yield app
    finally:
        app.close()


class FakeEmbedder:
    """Deterministyczne 64-wymiarowe embeddingi bez dostępu do HF/sieci."""

    def __init__(self) -> None:
        self.query_calls = 0
        self.passage_calls = 0

    @staticmethod
    def _encode(texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in zip(rows, texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                index = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "little") % 64
                row[index] += 1
            norm = np.linalg.norm(row)
            if norm:
                row /= norm
        return rows

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self.query_calls += 1
        return self._encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        self.passage_calls += 1
        return self._encode(texts)
