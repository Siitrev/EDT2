"""Task 13: grupowanie encji, filtr NER i porównanie spaCy/HuggingFace.

Żaden test nie pobiera modeli ani nie korzysta z sieci.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from edt.models import EntityFilter, EntityMention, SearchMethod
from edt.nlp.hf_ner import COARSE, HfNer, _blocks, compare_ner
from edt.service import RealService


def _add(service: RealService, tmp_path: Path, filename: str, body: str) -> int:
    path = tmp_path / filename
    path.write_text(body, encoding="utf-8")
    report = service.add_files([path])
    assert report.errors == [] and len(report.added) == 1
    return report.added[0].id


@pytest.fixture
def entity_corpus(service: RealService, tmp_path: Path) -> dict[str, int]:
    google1 = _add(
        service, tmp_path, "google1.txt",
        "Google develops neural search systems in London. " * 5 +
        "Alice Smith studies retrieval at Google. ",
    )
    google2 = _add(
        service, tmp_path, "google2.txt",
        "Google's neural retrieval architecture enables language models. " * 5 +
        "Google tests search systems in London. ",
    )
    other = _add(
        service, tmp_path, "other.txt",
        "Scientists investigate protein structures in biology laboratories. " * 5,
    )
    return {"google1": google1, "google2": google2, "other": other}


def test_list_entities_aggregates_by_lemma(service: RealService, entity_corpus: dict[str, int]) -> None:
    entries = service.list_entities()
    google = [entry for entry in entries if entry.lemma_key == "google" and entry.label == "ORG"]
    assert len(google) == 1
    assert google[0].n_docs == 2
    assert google[0].n_mentions >= 3
    assert google[0].display_text == "Google"


def test_list_entities_filters_label_and_text_query(service: RealService, entity_corpus: dict[str, int]) -> None:
    orgs = service.list_entities(label="ORG")
    assert orgs and {e.label for e in orgs} == {"ORG"}
    matches = service.list_entities(text_query=" GOOG ")
    assert matches and {e.lemma_key for e in matches} == {"google"}
    assert service.list_entities(label="PERSON", text_query="goog") == []
    assert service.list_entities(limit=0) == []


def test_list_entities_sorted_and_limited(service: RealService, entity_corpus: dict[str, int]) -> None:
    entries = service.list_entities(limit=2)
    assert len(entries) == 2
    assert [entry.n_mentions for entry in entries] == sorted(
        [entry.n_mentions for entry in entries], reverse=True,
    )


def test_entity_labels_are_real_and_sorted(service: RealService, entity_corpus: dict[str, int]) -> None:
    assert service.entity_labels() == sorted(service.entity_labels())
    assert {"ORG", "PERSON", "GPE"}.issubset(set(service.entity_labels()))


def test_documents_with_entity_snippets_contain_entity(
    service: RealService, entity_corpus: dict[str, int],
) -> None:
    docs = service.documents_with_entity("google", "ORG")
    assert {d.doc_id for d in docs} == {entity_corpus["google1"], entity_corpus["google2"]}
    for doc in docs:
        assert doc.n_mentions >= 1
        assert 1 <= len(doc.snippets) <= 3
        assert all("Google" in snippet for snippet in doc.snippets)
        assert all(len(snippet) <= 200 for snippet in doc.snippets)
        assert doc.title
    assert service.documents_with_entity("unknown", "ORG") == []


def test_occurrence_max_three_snippets(service: RealService, tmp_path: Path) -> None:
    _add(service, tmp_path, "many.txt", "Google improves search. " * 15)
    docs = service.documents_with_entity("google", "ORG")
    assert len(docs) == 1
    assert docs[0].n_mentions == 15
    assert len(docs[0].snippets) == 3


def test_top_entities_per_label(service: RealService, entity_corpus: dict[str, int]) -> None:
    result = service.top_entities(["PERSON", "ORG", "GPE"], n=1)
    assert set(result) == {"PERSON", "ORG", "GPE"}
    assert all(len(result[label]) <= 1 for label in result)
    assert all(row.label == label for label, rows in result.items() for row in rows)
    assert service.top_entities(["ORG"], n=0) == {"ORG": []}


def test_search_with_label_filter_only(service: RealService, entity_corpus: dict[str, int]) -> None:
    result = service.search(
        "neural", SearchMethod.KEYWORD, lemma_mode=False,
        entity_filter=EntityFilter(label="ORG"),
    )
    assert {hit.doc_id for hit in result} == {
        entity_corpus["google1"], entity_corpus["google2"],
    }
    result_both = service.search(
        "neural", SearchMethod.TFIDF,
        entity_filter=EntityFilter(label="ORG", lemma_key="google"),
    )
    assert {hit.doc_id for hit in result_both} == {
        entity_corpus["google1"], entity_corpus["google2"],
    }


def _mention(text: str, label: str, start: int, end: int, model: str = "spacy") -> EntityMention:
    return EntityMention(text=text, label=label, lemma_key=text.lower(), start=start, end=end, model=model)


def test_compare_ner_overlap_logic() -> None:
    spacy = [
        _mention("Google", "ORG", 0, 6),
        _mention("Alice", "PERSON", 10, 15),
        _mention("2026", "DATE", 20, 24),  # wyłączone z porównania
        _mention("London", "GPE", 30, 36),
    ]
    hf = [
        _mention("Google Inc", "ORG", 0, 10, "hf"),
        _mention("Alice", "PER", 10, 15, "hf"),
        _mention("Berlin", "LOC", 40, 46, "hf"),
    ]
    result = compare_ner(spacy, hf, doc_id=17)
    assert result.doc_id == 17
    assert result.spacy_counts == {"LOC": 1, "ORG": 1, "PER": 1}
    assert result.hf_counts == {"LOC": 1, "ORG": 1, "PER": 1}
    assert result.agreed == 2
    assert result.only_spacy == ["London (LOC)"]
    assert result.only_hf == ["Berlin (LOC)"]


def test_compare_ner_mismatched_label_not_agreed() -> None:
    result = compare_ner([_mention("Google", "ORG", 0, 6)],
                         [_mention("Google", "PER", 0, 6, "hf")], 1)
    assert result.agreed == 0
    assert result.only_spacy == ["Google (ORG)"]
    assert result.only_hf == ["Google (PER)"]


def test_compare_ner_each_hf_matched_once() -> None:
    result = compare_ner(
        [_mention("Alpha", "ORG", 0, 5), _mention("Alpha team", "ORG", 0, 10)],
        [_mention("Alpha", "ORG", 0, 5, "hf")], 7,
    )
    assert result.agreed == 1
    assert len(result.only_spacy) == 1
    assert result.only_hf == []


def test_compare_ner_maximum_matching_and_unique_differences() -> None:
    result = compare_ner(
        [_mention("A", "ORG", 0, 10), _mention("B", "ORG", 0, 5)],
        [_mention("X", "ORG", 0, 5, "hf"), _mention("Y", "ORG", 5, 10, "hf")], 5,
    )
    assert result.agreed == 2
    assert result.only_spacy == result.only_hf == []
    empty = compare_ner([_mention("01", "CARDINAL", 0, 2)], [], 1)
    assert not empty.spacy_counts and not empty.only_spacy


def test_hf_blocks_preserve_original_offsets() -> None:
    text = "Alpha " * 440 + "Google finishes this paper."
    blocks = list(_blocks(text))
    assert len(blocks) > 1
    assert all(len(block) <= 2000 for block, _ in blocks)
    assert "".join(block for block, _ in blocks) == text
    assert all(text[offset:offset + len(block)] == block for block, offset in blocks)


def test_hf_ner_predict_offsets_without_download() -> None:
    ner = HfNer("dummy/model")
    assert ner._pipeline is None
    calls: list[str] = []

    def fake_pipe(block: str) -> list[dict]:
        calls.append(block)
        return [
            {"start": m.start(), "end": m.end(), "entity_group": "ORG", "word": "Not the actual text"}
            for m in re.finditer("Google", block)
        ]

    ner._pipeline = fake_pipe
    text = "Some arbitrary words. " * 115 + "Google researches search."  # > 2000 znaków
    mentions = ner.predict(text)
    assert len(calls) >= 2
    assert len(mentions) == 1
    assert mentions[0].text == "Google" and mentions[0].label == "ORG"
    assert mentions[0].model == "hf"
    assert text[mentions[0].start:mentions[0].end] == "Google"
    assert ner.predict(" \n  ") == []


def test_hf_ner_invalid_offsets_are_discarded() -> None:
    ner = HfNer("dummy")
    ner._pipeline = lambda text: [
        {"start": -2, "end": 3, "entity_group": "ORG"},
        {"start": 10_000, "end": 10_001, "entity_group": "ORG"},
        {"start": 2, "end": 2, "entity_group": "ORG"},
        {"start": 0, "end": 4, "entity": "B-PER"},
    ]
    result = ner.predict("John writes research papers.")
    assert len(result) == 1 and result[0].label == "PER"
    assert result[0].text == "John"


def test_hf_pipeline_lazy_loading_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    seen: list[tuple[tuple, dict]] = []

    def fake_factory(*args, **kwargs):
        seen.append((args, kwargs))
        return lambda text: []

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=fake_factory))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ner = HfNer("dummy")
    assert seen == []
    assert ner.predict("Hello World") == []
    assert seen[0][0] == ("ner",)
    assert seen[0][1]["device"] == 0
    # "first" skleja podsłowa WordPiece w całe wyrazy ("Artific"+"ial" -> "Artificial").
    assert seen[0][1]["aggregation_strategy"] == "first"
    assert seen[0][1]["model"] == "dummy"
    assert ner.predict("Hello World") == []
    assert len(seen) == 1


def test_real_service_compare_ner_does_not_store_hf(
    service: RealService, tmp_path: Path,
) -> None:
    doc_id = _add(service, tmp_path, "comparisons.txt", "Google and Alice Smith work in London. " * 5)
    before = service.db.entities()
    calls: list[str] = []

    class FakeHf:
        def predict(self, text: str) -> list[EntityMention]:
            calls.append(text)
            pos = text.index("Google")
            return [_mention("Google", "ORG", pos, pos + 6, "hf")]

    service.hf_ner = FakeHf()
    outcome = service.compare_ner(doc_id)
    assert outcome.doc_id == doc_id
    assert outcome.agreed == 1
    assert len(calls) == 1
    assert service.db.entities() == before
    assert all(e.model == "spacy" for _, e in service.db.entities())


def test_real_service_compare_ner_unknown_document(service: RealService) -> None:
    with pytest.raises(KeyError):
        service.compare_ner(9_999)


def test_empty_database_entity_methods(service: RealService) -> None:
    assert service.entity_labels() == []
    assert service.list_entities() == []
    assert service.top_entities(["ORG", "GPE"]) == {"ORG": [], "GPE": []}
    assert service.documents_with_entity("google", "ORG") == []
