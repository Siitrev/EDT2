"""Regresje dla uwag z przeglądu kodu zadań 5–15."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from edt.ingest.chunker import make_chunks
from edt.ingest.clean import clean_text, strip_references
from edt.models import SearchMethod
from edt.nlp.hf_ner import HfNer, _token_blocks
from edt.nlp.pipeline import NlpPipeline
from edt.service import RealService

TEXT = "The network of the models and the data in the network. " * 10


def _add(service: RealService, tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    report = service.add_files([path])
    assert not report.errors and len(report.added) == 1
    return report.added[0].id


# --- bramka zapytań bez treści (Review Focus #3) ---

@pytest.mark.parametrize("query", ["the of and", "OR", "AND OR", '"', "the", '"the of"'])
@pytest.mark.parametrize("method", list(SearchMethod))
def test_contentless_query_returns_empty_for_every_method(service, tmp_path, query, method):
    _add(service, tmp_path, "a.txt", TEXT)
    assert service.search(query, method) == []


def test_compare_contentless_query_all_lists_empty(service, tmp_path):
    _add(service, tmp_path, "a.txt", TEXT)
    result = service.compare("the OR and")
    assert all(hits == [] for hits in result.hits.values())
    assert result.rows == []


def test_query_with_content_word_still_searches_all_methods(service, tmp_path):
    _add(service, tmp_path, "a.txt", TEXT)
    for method in SearchMethod:
        assert service.search("the network", method), method


# --- bibliografia bez samodzielnego nagłówka "References" ---

BODY = "Neural networks learn representations from data in many settings. " * 40
REFS = "".join(f"[{i}] A. Author{i}, B. Writer, Phys. Rev. Lett. {i}, 100 (2019).\n" for i in range(1, 13))


def test_strip_references_numbered_heading():
    text = BODY + "\n7 References\n" + REFS
    out = strip_references(text)
    assert "Author3" not in out and out.startswith("Neural networks")


def test_strip_references_roman_numbered_heading():
    text = BODY + "\nVII. REFERENCES\n" + REFS
    assert "Author3" not in strip_references(text)


def test_bracket_reference_run_removed_and_supplement_kept():
    supplement = "\n\nSupplementary Material\nAdditional experiments on evolutionary search are described here."
    text = BODY + "\n" + REFS + supplement
    out = strip_references(text)
    assert "Author1" not in out and "Author12" not in out and "Phys. Rev." not in out
    assert "Supplementary Material" in out and "evolutionary search" in out
    assert out.startswith("Neural networks")


def test_inline_bracket_citations_are_not_removed():
    text = ("Prior work [1] and later studies [2], [3] showed gains.\n" * 30) + BODY
    assert strip_references(text) == text


def test_clean_text_removes_bracket_reference_run():
    out = clean_text(BODY + "\n" + REFS, strip_references=True)
    assert "Author5" not in out


# --- szum w encjach: "Fig.", "et al.", skróty czasopism ---

def _ruler_pipeline(patterns):
    import spacy
    from spacy.language import Language

    if "review_lower_lemma" not in Language.factories:
        @Language.component("review_lower_lemma")
        def _lower_lemma(doc):
            for tok in doc:
                tok.lemma_ = tok.text.lower()
            return doc

    nlp = spacy.blank("en")
    nlp.add_pipe("review_lower_lemma")
    nlp.add_pipe("entity_ruler").add_patterns(patterns)
    pipeline = NlpPipeline("synthetic")
    pipeline._nlp = nlp
    return pipeline


def test_junk_entities_are_dropped_real_names_kept():
    pipeline = _ruler_pipeline([
        {"label": "PERSON", "pattern": "Fig"},
        {"label": "PERSON", "pattern": [{"LOWER": "et"}, {"LOWER": "al"}]},
        {"label": "PERSON", "pattern": "al"},
        {"label": "PERSON", "pattern": "RL"},
        {"label": "ORG", "pattern": "Phys"},
        {"label": "PERSON", "pattern": "Vol"},
        {"label": "PERSON", "pattern": "Oja"},
        {"label": "PERSON", "pattern": [{"TEXT": "Kenneth"}, {"TEXT": "Stanley"}]},
        {"label": "ORG", "pattern": "NASA"},
    ])
    text = "See Fig 2 and Smith et al and al. RL agents. Phys Vol 3. Oja and Kenneth Stanley work at NASA."
    keys = {e.lemma_key for e in pipeline.analyze(text, make_chunks(text)).entities}
    assert keys == {"oja", "kenneth stanley", "nasa"}


def test_trailing_et_al_is_not_part_of_entity_key():
    pipeline = _ruler_pipeline([
        {"label": "PERSON", "pattern": [{"TEXT": "Stanley"}, {"LOWER": "et"}, {"LOWER": "al"}]},
    ])
    text = "As shown by Stanley et al. in their work on neuroevolution of networks."
    keys = [e.lemma_key for e in pipeline.analyze(text, make_chunks(text)).entities]
    assert keys == ["stanley"]


# --- szybki start: ciężkie biblioteki ładowane dopiero przy użyciu ---

def test_creating_real_service_does_not_import_heavy_ml_libraries(tmp_path):
    code = (
        "import sys\n"
        "from edt.config import load_settings\n"
        "from edt.service import RealService\n"
        f"s = RealService(load_settings(r'{tmp_path / 'data'}'))\n"
        "s.close()\n"
        "heavy = [m for m in ('torch', 'sentence_transformers', 'transformers') if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"zaimportowane przy starcie: {out.stdout.strip()}"


# --- HF NER: bloki mieszczące się w limicie tokenów modelu ---

class _SubwordTokenizer:
    """Tnie każde słowo na kawałki po 2 znaki, jak gęsty tokenizer WordPiece."""

    model_max_length = 512

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        offsets = []
        for m in re.finditer(r"\S+", text):
            for s in range(m.start(), m.end(), 2):
                offsets.append((s, min(s + 2, m.end())))
        return {"offset_mapping": offsets}


class _FakeHfPipeline:
    def __init__(self):
        self.tokenizer = _SubwordTokenizer()
        self.blocks: list[str] = []

    def __call__(self, block: str):
        n_tokens = len(self.tokenizer(block, return_offsets_mapping=True)["offset_mapping"])
        assert n_tokens <= 510, f"blok ma {n_tokens} tokenów, model obetnie resztę"
        self.blocks.append(block)
        return [
            {"start": m.start(), "end": m.end(), "entity_group": "ORG"}
            for m in re.finditer("Google", block)
        ]


def test_hf_blocks_respect_token_limit_and_keep_every_entity():
    # 2000 znaków takiego tekstu to ~1000 tokenów: stary podział po znakach obcinał końcówkę bloku.
    text = " ".join(f"eq{i:03d} Google" for i in range(400))
    pipe = _FakeHfPipeline()
    ner = HfNer("dummy")
    ner._pipeline = pipe
    mentions = ner.predict(text)
    assert len(mentions) == 400
    assert all(text[m.start:m.end] == "Google" for m in mentions)
    assert "".join(pipe.blocks).replace(" ", "") == text.replace(" ", "")


def test_token_blocks_cover_text_without_gaps():
    text = "alpha beta  gamma\n\ndelta " * 50
    offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    blocks = list(_token_blocks(text, offsets, max_tokens=7))
    assert "".join(b for b, _ in blocks) == text
    assert all(text[o:o + len(b)] == b for b, o in blocks)
    assert all(len(re.findall(r"\S+", b)) <= 7 for b, _ in blocks)
