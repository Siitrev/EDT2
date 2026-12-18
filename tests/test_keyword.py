"""Task 9: parser AND/OR, ranking słów kluczowych, lematy i filtr encji."""

from __future__ import annotations

from pathlib import Path

import pytest

from edt.models import EntityFilter, SearchMethod
from edt.search.keyword import KeywordSearcher
from edt.search.query import parse_query
from edt.service import RealService


def _add(service: RealService, tmp_path: Path, filename: str, text: str) -> int:
    path = tmp_path / filename
    path.write_text(text, encoding="utf-8")
    report = service.add_files([path])
    assert len(report.added) == 1, report
    return report.added[0].id


@pytest.fixture
def corpus(service: RealService, tmp_path: Path):
    """Korpus z deterministycznym NER niezależnym od przewidywań spaCy.

    Mały model statystyczny nie gwarantuje przypisania etykiety ORG do
    `Google` w każdym kontekście. Lokalny EntityRuler działa jedynie w tej
    fixture, a produkcyjny pipeline pozostaje nietknięty.
    """
    nlp = service.nlp.nlp
    ruler_name = "task9_test_entity_ruler"
    ruler = nlp.add_pipe(
        "entity_ruler", name=ruler_name, last=True,
        config={"overwrite_ents": True},
    )
    ruler.add_patterns([
        {"label": "ORG", "pattern": "Google"},
        {"label": "PERSON", "pattern": "Alice Smith"},
    ])
    try:
        docs = {
            "neural": _add(
                service, tmp_path, "neural.txt",
                "Google develops neural network models in London. "
                "The neural network architecture supports scientific retrieval tasks. "
                "Several researchers also investigate deep neural ranking algorithms.",
            ),
            "transformer": _add(
                service, tmp_path, "transformer.txt",
                "Transformer attention improves sequence processing. "
                "Google researchers analyze transformer attention for computer science. "
                "These experiments report relevant methods and useful evaluation measures.",
            ),
            "security": _add(
                service, tmp_path, "security.txt",
                "Alice Smith studies network security for modern organizations. "
                "Firewalls protect computer networks from unauthorized access. "
                "Researchers investigate encryption and application security models.",
            ),
        }
        # Sprawdza faktyczny zapis encji do SQLite, zanim przetestujemy filtr.
        for doc_key, expected_label, expected_key in (
            ("neural", "ORG", "google"),
            ("transformer", "ORG", "google"),
            ("security", "PERSON", "alice smith"),
        ):
            entries = service.get_document(docs[doc_key]).entities
            assert any(e.label == expected_label and e.lemma_key == expected_key for e in entries), (
                f"Brak encji {expected_key} ({expected_label}) w {doc_key}: {entries}"
            )
        yield docs
    finally:
        nlp.remove_pipe(ruler_name)


def test_parse_phrase_and_or() -> None:
    assert parse_query('"neural network" OR transformer attention').groups == [
        [["neural", "network"]],
        [["transformer"], ["attention"]],
    ]


def test_parse_unclosed_quote() -> None:
    assert parse_query('  "neural network  ').groups == [[["neural", "network"]]]
    assert parse_query(" ").groups == []
    assert parse_query('"" OR OR ').groups == []


def test_parse_explicit_and_multiple_or() -> None:
    assert parse_query('Google AND "neural network" OR attention AND BERT').groups == [
        [["google"], ["neural", "network"]],
        [["attention"], ["bert"]],
    ]
    assert parse_query("OR alpha OR OR beta OR").groups == [
        [["alpha"]], [["beta"]],
    ]
    assert parse_query('"OR" lowercase_or').groups == [[['or'], ['lowercase_or']]]


def test_exact_vs_lemma(service: RealService, tmp_path: Path) -> None:
    doc_id = _add(
        service, tmp_path, "singular.txt",
        "The network provides information retrieval across many computers. "
        "Scientific publications discuss machine learning and computational methods.",
    )
    assert service.search("networks", SearchMethod.KEYWORD, lemma_mode=False) == []
    hits = service.search("networks", SearchMethod.KEYWORD, lemma_mode=True)
    assert len(hits) == 1 and hits[0].doc_id == doc_id
    assert hits[0].rank == 1 and "network" in hits[0].snippet.lower()


def test_and_requires_all_terms(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("Google AND neural", SearchMethod.KEYWORD, lemma_mode=False)
    assert [hit.doc_id for hit in hits] == [corpus["neural"]]
    assert service.search('"neural security"', SearchMethod.KEYWORD, lemma_mode=False) == []


def test_or_combines_groups(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search('"neural network" OR transformer attention', SearchMethod.KEYWORD, lemma_mode=False)
    assert {hit.doc_id for hit in hits} == {corpus["neural"], corpus["transformer"]}
    assert all(hit.score > 0 for hit in hits)


def test_score_counts_hits_and_ranks_from_one(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("neural OR security", SearchMethod.KEYWORD, lemma_mode=False)
    assert [hit.doc_id for hit in hits] == [corpus["neural"], corpus["security"]]
    assert [hit.score for hit in hits] == [3.0, 2.0]
    assert [hit.rank for hit in hits] == [1, 2]
    assert all(hit.title and hit.snippet for hit in hits)


def test_tie_breaks_by_doc_id(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("Google", SearchMethod.KEYWORD, lemma_mode=False)
    assert [hit.doc_id for hit in hits] == [corpus["neural"], corpus["transformer"]]
    assert [hit.score for hit in hits] == [1.0, 1.0]


def test_phrase_is_contiguous_and_word_bounded(service: RealService, tmp_path: Path) -> None:
    first = _add(service, tmp_path, "one.txt",
                 "The neural network model helps researchers classify documents efficiently. "
                 "Many experiments compare scientific information retrieval approaches.")
    _add(service, tmp_path, "two.txt",
         "Researchers investigated a neural collaborative network architecture. "
         "This scientific document also contains biomedical information and methods.")
    assert [x.doc_id for x in service.search('"neural network"', SearchMethod.KEYWORD, lemma_mode=False)] == [first]
    assert service.search("neura", SearchMethod.KEYWORD, lemma_mode=False) == []


def test_exact_regex_escapes_special_characters(service: RealService, tmp_path: Path) -> None:
    first = _add(service, tmp_path, "safe.txt",
        "A team writes C++ programs to test network algorithms. "
        "The published documentation discusses reliable scientific computing.")
    assert service.search("(network", SearchMethod.KEYWORD, lemma_mode=False) == []
    hits = service.search("network", SearchMethod.KEYWORD, lemma_mode=False)
    assert len(hits) == 1 and hits[0].doc_id == first


def test_empty_query_returns_empty(service: RealService, corpus: dict[str, int]) -> None:
    assert service.search("", SearchMethod.KEYWORD) == []
    assert service.search(" \n\t ", SearchMethod.KEYWORD) == []
    assert service.search("OR", SearchMethod.KEYWORD) == []
    assert service.search('""', SearchMethod.KEYWORD) == []
    assert service.search("Google", SearchMethod.KEYWORD, top_k=0) == []


def test_empty_corpus_and_after_delete(service: RealService, tmp_path: Path) -> None:
    assert service.search("network", SearchMethod.KEYWORD) == []
    doc_id = _add(service, tmp_path, "paper.txt",
                  "A network system can process scientific documents. "
                  "This example includes additional content for robust extraction.")
    assert service.search("network", SearchMethod.KEYWORD)
    service.delete_document(doc_id)
    assert service.search("network", SearchMethod.KEYWORD) == []


def test_entity_filter_restricts_docs(service: RealService, corpus: dict[str, int]) -> None:
    unfiltered = service.search("models OR researchers", SearchMethod.KEYWORD, lemma_mode=False)
    assert len(unfiltered) >= 2
    hits = service.search("models OR researchers", SearchMethod.KEYWORD, lemma_mode=False,
                          entity_filter=EntityFilter(lemma_key="google", label="ORG"))
    assert all(hit.doc_id != corpus["security"] for hit in hits)
    assert {hit.doc_id for hit in hits} == {corpus["neural"], corpus["transformer"]}
    assert service.search("network", SearchMethod.KEYWORD,
                          entity_filter=EntityFilter(label="UNKNOWN")) == []


def test_entity_filter_label_only(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("network OR attention", SearchMethod.KEYWORD, lemma_mode=False,
                          entity_filter=EntityFilter(label="ORG"))
    assert {hit.doc_id for hit in hits} == {corpus["neural"], corpus["transformer"]}
    hits = service.search("network", SearchMethod.KEYWORD, lemma_mode=False,
                          entity_filter=EntityFilter(label="PERSON"))
    assert [hit.doc_id for hit in hits] == [corpus["security"]]


def test_top_k_returns_ranked_prefix(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("network OR transformer", SearchMethod.KEYWORD, lemma_mode=False, top_k=1)
    assert len(hits) == 1 and hits[0].rank == 1
    assert hits[0].doc_id in corpus.values()


def test_lemma_phrase_and_snippet(service: RealService, tmp_path: Path) -> None:
    doc_id = _add(service, tmp_path, "lemmas.txt",
        "Networks train at Google in London. "
        "Several networks were trained by engineers to improve scientific document retrieval. "
        "Experiments show performance improvements across information systems.")
    hits = service.search('"network train"', SearchMethod.KEYWORD, lemma_mode=True)
    assert [hit.doc_id for hit in hits] == [doc_id]
    assert hits[0].snippet and len(hits[0].snippet) <= 301
    assert hits[0].rank == 1


def test_direct_searcher_doc_ids(service: RealService, corpus: dict[str, int]) -> None:
    engine = KeywordSearcher(service.db, service.nlp)
    assert {h.doc_id for h in engine.search("Google", lemma_mode=False)} == {
        corpus["neural"], corpus["transformer"]
    }
    assert [h.doc_id for h in engine.search("Google", lemma_mode=False,
                                             doc_ids={corpus["transformer"]})] == [corpus["transformer"]]
    assert engine.search("Google", lemma_mode=False, doc_ids=set()) == []
