"""Task 10: TF-IDF ranking, chunks, empty corpus and index invalidation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from edt.models import EntityFilter, SearchMethod
from edt.search.tfidf import TfidfSearcher
from edt.service import RealService


def _add(service: RealService, tmp_path: Path, name: str, text: str) -> int:
    source = tmp_path / name
    source.write_text(text, encoding="utf-8")
    report = service.add_files([source])
    assert len(report.added) == 1, report
    return report.added[0].id


@pytest.fixture
def corpus(service: RealService, tmp_path: Path) -> dict[str, int]:
    return {
        "neural": _add(
            service, tmp_path, "neural.txt",
            "Neural retrieval neural retrieval neural model with machine learning. "
            "We train ranking architectures for information access and scientific articles. "
            "Researchers evaluate neural approaches on search datasets.",
        ),
        "language": _add(
            service, tmp_path, "language.txt",
            "Transformer language models employ attention for text generation. "
            "Researchers compare transformers using standard benchmarks and metrics. "
            "This scientific article introduces methods for natural language processing.",
        ),
        "biology": _add(
            service, tmp_path, "biology.txt",
            "Molecular biology experiments reveal protein functions in cellular systems. "
            "New sequencing methods are applied to biomedical datasets. "
            "These scientific articles describe laboratory measurements and results.",
        ),
    }


def test_ranking_prefers_relevant_doc(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("neural retrieval", SearchMethod.TFIDF)
    assert hits and hits[0].doc_id == corpus["neural"]
    assert hits[0].rank == 1 and hits[0].score > 0


def test_query_only_stopwords_empty(service: RealService, corpus: dict[str, int]) -> None:
    assert service.search("the of and", SearchMethod.TFIDF) == []
    assert service.search("   ", SearchMethod.TFIDF) == []
    assert service.search("unknownoutofvocabularyterm", SearchMethod.TFIDF) == []


def test_empty_corpus_no_error(service: RealService) -> None:
    assert service.search("neural", SearchMethod.TFIDF) == []
    assert service.tfidf_searcher.top_terms(10) == []


def test_refit_after_delete(service: RealService, corpus: dict[str, int]) -> None:
    removed_id = corpus["neural"]
    assert any(hit.doc_id == removed_id for hit in service.search("neural", SearchMethod.TFIDF))
    service.delete_document(removed_id)
    assert all(hit.doc_id != removed_id for hit in service.search("neural", SearchMethod.TFIDF))
    for doc in service.list_documents():
        service.delete_document(doc.id)
    assert service.search("neural", SearchMethod.TFIDF) == []
    assert service.tfidf_searcher.top_terms(20) == []


def test_scores_finite_and_descending(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("scientific research methods", SearchMethod.TFIDF)
    assert hits
    assert all(math.isfinite(hit.score) and 0 < hit.score <= 1.0 + 1e-8 for hit in hits)
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))


def test_snippet_from_best_chunk(service: RealService, tmp_path: Path) -> None:
    # 450 words -> three chunks at 0, 150, 300. Only the last one
    # contains unique word "quasar" and should be the snippet source.
    words = ["ordinary"] * 310 + ["quasar"] * 20 + ["astronomy"] * 120
    doc_id = _add(service, tmp_path, "long.txt", " ".join(words))
    hits = service.search("quasar astronomy", SearchMethod.TFIDF)
    assert len(hits) == 1 and hits[0].doc_id == doc_id
    assert hits[0].snippet.startswith("ordinary")
    assert "quasar" in hits[0].snippet or "astronomy" in hits[0].snippet
    direct = service.tfidf_searcher.search(service.nlp.lemmatize_query("quasar astronomy")[1])
    best_id = direct[0][2]
    chunk = next(c for c in service.db.all_chunks() if c.id == best_id)
    assert hits[0].snippet == chunk.text[:300].strip()
    assert "quasar" in chunk.text


def test_entity_filter_applies(service: RealService, tmp_path: Path) -> None:
    # No dependence on statistical NER predictions: a controlled rule is
    # attached only within this test. Production spaCy is unchanged.
    nlp = service.nlp.nlp
    name = "task10_entity_rule"
    ruler = nlp.add_pipe("entity_ruler", name=name, last=True,
                         config={"overwrite_ents": True})
    ruler.add_patterns([{"label": "ORG", "pattern": "Google"},
                        {"label": "PERSON", "pattern": "Alice Smith"}])
    try:
        google = _add(
            service, tmp_path, "google.txt",
            "Google uses neural retrieval technology for information access. "
            "The research team describes reliable evaluation techniques in scientific publications.",
        )
        person = _add(
            service, tmp_path, "alice.txt",
            "Alice Smith uses neural retrieval methods for research projects. "
            "The laboratory analyzes scientific publications with modern retrieval technology.",
        )
    finally:
        nlp.remove_pipe(name)
    all_hits = service.search("retrieval", SearchMethod.TFIDF)
    assert {hit.doc_id for hit in all_hits} == {google, person}
    org = service.search("retrieval", SearchMethod.TFIDF, entity_filter=EntityFilter(label="ORG"))
    assert [hit.doc_id for hit in org] == [google]
    per = service.search("retrieval", SearchMethod.TFIDF,
                         entity_filter=EntityFilter(lemma_key="alice smith", label="PERSON"))
    assert [hit.doc_id for hit in per] == [person]
    assert service.search("retrieval", SearchMethod.TFIDF,
                          entity_filter=EntityFilter(label="EVENT")) == []


def test_top_k_and_snippet_limit(service: RealService, corpus: dict[str, int]) -> None:
    hits = service.search("scientific", SearchMethod.TFIDF, top_k=2)
    assert len(hits) == 2 and [hit.rank for hit in hits] == [1, 2]
    assert all(len(hit.snippet) <= 300 for hit in hits)
    assert service.search("scientific", SearchMethod.TFIDF, top_k=0) == []


def test_reopen_existing_index(service: RealService, corpus: dict[str, int]) -> None:
    fresh = RealService(service.settings, nlp=service.nlp)
    try:
        hits = fresh.search("neural retrieval", SearchMethod.TFIDF)
        assert hits and hits[0].doc_id == corpus["neural"]
    finally:
        fresh.close()


def test_searcher_direct_best_chunk_and_top_terms() -> None:
    index = TfidfSearcher()
    index.fit(
        [(1, "network network neural"), (2, "network model")],
        [(101, 1, "model"), (102, 1, "network neural"), (201, 2, "network model")],
    )
    assert index.top_terms(3) == [("network", 3), ("model", 1), ("neural", 1)]
    hits = index.search(["neural"])
    assert len(hits) == 1 and hits[0][0] == 1 and hits[0][2] == 102
    assert index.search(["network"], doc_ids={2})[0][0] == 2
    assert index.search(["network"], doc_ids=set()) == []
    assert index.top_terms(0) == []


def test_searcher_resets_on_empty_and_stopword_only_corpus() -> None:
    index = TfidfSearcher()
    index.fit([(1, "alpha beta")], [(1, 1, "alpha")])
    assert index.search(["alpha"])
    index.fit([], [])
    assert index.search(["alpha"]) == []
    assert index.top_terms(10) == []
    index.fit([(1, ""), (2, " ")], [(1, 1, "")])
    assert index.search(["alpha"]) == []
    index.fit([(1, "alpha"), (2, "")], [(1, 1, "alpha"), (2, 2, "")])
    assert [row[0] for row in index.search(["alpha"])] == [1]


def test_score_tie_breaks_by_document_id() -> None:
    index = TfidfSearcher()
    index.fit([(9, "alpha beta"), (3, "alpha beta")], [])
    assert [row[0] for row in index.search(["alpha"])] == [3, 9]
    assert all(row[2] is None for row in index.search(["alpha"]))
