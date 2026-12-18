"""Task 12: ranking union, overlap@k, Jaccard@k, oraz RealService.compare."""

from __future__ import annotations

from pathlib import Path

import pytest

from edt.models import (
    METHOD_PAIRS,
    ComparisonResult,
    EntityFilter,
    SearchHit,
    SearchMethod as M,
)
from edt.search.compare import compare_rankings
from edt.service import RealService


def _hit(doc_id: int, rank: int, title: str | None = None) -> SearchHit:
    return SearchHit(doc_id=doc_id, title=title or f"Document {doc_id}",
                     score=1.0 / rank, snippet="Example", rank=rank)


def test_overlap_and_jaccard_values() -> None:
    hits = {
        M.KEYWORD: [_hit(1, 1), _hit(2, 2), _hit(3, 3)],
        M.TFIDF: [_hit(2, 1), _hit(3, 2), _hit(4, 3)],
        M.SEMANTIC: [_hit(3, 1), _hit(4, 2), _hit(5, 3)],
    }
    result = compare_rankings("example", 3, hits)
    assert result.query == "example" and result.top_k == 3
    assert list(result.overlap) == METHOD_PAIRS
    assert result.overlap[M.KEYWORD, M.TFIDF] == 2
    assert result.jaccard[M.KEYWORD, M.TFIDF] == pytest.approx(0.5)
    assert result.overlap[M.KEYWORD, M.SEMANTIC] == 1
    assert result.jaccard[M.KEYWORD, M.SEMANTIC] == pytest.approx(0.2)
    assert result.overlap[M.TFIDF, M.SEMANTIC] == 2
    assert result.jaccard[M.TFIDF, M.SEMANTIC] == pytest.approx(0.5)
    assert len(result.rows) == 5
    assert all(set(row.ranks) == set(M) for row in result.rows)


def test_missing_rank_is_none() -> None:
    result = compare_rankings("x", 5, {
        M.KEYWORD: [_hit(10, 1, "Zebra")],
        M.TFIDF: [_hit(20, 1, "Alpha")],
        M.SEMANTIC: [],
    })
    assert [row.doc_id for row in result.rows] == [20, 10]  # tytuł rozstrzyga remis
    assert result.rows[0].ranks == {M.KEYWORD: None, M.TFIDF: 1, M.SEMANTIC: None}
    assert result.rows[1].ranks == {M.KEYWORD: 1, M.TFIDF: None, M.SEMANTIC: None}
    assert result.overlap[M.KEYWORD, M.TFIDF] == 0


def test_sort_by_best_rank_then_title_then_id() -> None:
    result = compare_rankings("query", 3, {
        M.KEYWORD: [_hit(5, 3, "Omega"), _hit(9, 1, "Zed"), _hit(7, 2, "Alpha")],
        M.TFIDF: [_hit(1, 1, "Beta"), _hit(6, 2, "alpha")],
        M.SEMANTIC: [_hit(2, 1, "Beta"), _hit(3, 2, "Gamma")],
    })
    assert [row.doc_id for row in result.rows] == [1, 2, 9, 6, 7, 3, 5]


def test_all_empty_jaccard_zero() -> None:
    result = compare_rankings("", 10, {})
    assert result.hits == {method: [] for method in M}
    assert result.rows == []
    assert result.overlap == {pair: 0 for pair in METHOD_PAIRS}
    assert result.jaccard == {pair: 0.0 for pair in METHOD_PAIRS}


def test_top_k_applies_to_metrics_and_does_not_mutate_input() -> None:
    kw = [_hit(1, 1), _hit(2, 2), _hit(3, 3)]
    tf = [_hit(4, 1), _hit(2, 2), _hit(3, 3)]
    result = compare_rankings("q", 2, {M.KEYWORD: kw, M.TFIDF: tf})
    assert result.overlap[M.KEYWORD, M.TFIDF] == 1
    assert result.jaccard[M.KEYWORD, M.TFIDF] == pytest.approx(1 / 3)
    assert len(result.hits[M.KEYWORD]) == 2
    assert len(kw) == 3 and len(tf) == 3
    assert {row.doc_id for row in result.rows} == {1, 2, 4}
    assert compare_rankings("q", 0, {M.KEYWORD: kw}).rows == []


def test_duplicate_hit_does_not_inflate_overlap() -> None:
    result = compare_rankings("q", 2, {
        M.KEYWORD: [_hit(7, 1), _hit(7, 2), _hit(8, 3)],
        M.TFIDF: [_hit(7, 1)],
    })
    assert result.overlap[M.KEYWORD, M.TFIDF] == 1
    assert len(result.rows) == 2
    assert len(result.hits[M.KEYWORD]) == 2


def test_service_compare_same_filter_for_all_methods(
    service: RealService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    filt = EntityFilter(lemma_key="google", label="ORG")
    called: list[tuple[str, M, int, EntityFilter | None, bool]] = []

    def fake_search(query: str, method: M, top_k: int = 10,
                    entity_filter: EntityFilter | None = None,
                    lemma_mode: bool = True) -> list[SearchHit]:
        called.append((query, method, top_k, entity_filter, lemma_mode))
        return [_hit(42, 1, "Shared Document")] if method != M.SEMANTIC else []

    monkeypatch.setattr(service, "search", fake_search)
    result = service.compare("deep retrieval", 5, filt, lemma_mode=False)
    assert called == [
        ("deep retrieval", M.KEYWORD, 5, filt, False),
        ("deep retrieval", M.TFIDF, 5, filt, True),
        ("deep retrieval", M.SEMANTIC, 5, filt, True),
    ]
    assert isinstance(result, ComparisonResult)
    assert result.rows[0].ranks == {M.KEYWORD: 1, M.TFIDF: 1, M.SEMANTIC: None}


def _add(service: RealService, tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    report = service.add_files([path])
    assert not report.errors and len(report.added) == 1
    return report.added[0].id


def test_real_service_compare_end_to_end(service: RealService, tmp_path: Path) -> None:
    first = _add(service, tmp_path, "language.txt",
                 "Neural language models and search engines use document retrieval. " * 5)
    second = _add(service, tmp_path, "biology.txt",
                  "Proteins and experiments in molecular biology use laboratory methods. " * 5)
    comparison = service.compare("neural models", top_k=2)
    assert set(comparison.hits) == set(M)
    assert comparison.rows
    assert all(len(results) <= 2 for results in comparison.hits.values())
    expected_ids = {h.doc_id for hits in comparison.hits.values() for h in hits}
    assert {r.doc_id for r in comparison.rows} == expected_ids
    assert first in expected_ids
    assert expected_ids <= {first, second}
    for first_method, second_method in METHOD_PAIRS:
        a = {hit.doc_id for hit in comparison.hits[first_method]}
        b = {hit.doc_id for hit in comparison.hits[second_method]}
        assert comparison.overlap[first_method, second_method] == len(a & b)
        assert comparison.jaccard[first_method, second_method] == pytest.approx(
            len(a & b) / len(a | b) if a | b else 0.0
        )


def test_real_service_compare_respects_entity_filter(service: RealService, tmp_path: Path) -> None:
    google = _add(service, tmp_path, "google.txt",
                  "Google researches neural retrieval models and search engines. " * 5)
    _add(service, tmp_path, "other.txt",
         "Scientists at a laboratory study neural retrieval methods for research. " * 5)
    result = service.compare("neural retrieval", top_k=10, entity_filter=EntityFilter(label="ORG"))
    assert {row.doc_id for row in result.rows} == {google}
    assert all(hit.doc_id == google for hits in result.hits.values() for hit in hits)


def test_real_service_compare_empty_corpus_and_query(service: RealService) -> None:
    for q in ("", "   ", "neural retrieval"):
        result = service.compare(q)
        assert result.rows == []
        assert result.hits == {method: [] for method in M}
        assert result.overlap == {pair: 0 for pair in METHOD_PAIRS}
        assert result.jaccard == {pair: 0.0 for pair in METHOD_PAIRS}
