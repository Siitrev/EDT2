"""Task 14 — statystyki korpusu bez sieci ani modeli HF."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from matplotlib.figure import Figure

from edt.models import DocumentInfo
from edt.service import RealService
from edt.stats import compute_stats


def _info(doc_id: int, n_words: int, source: str = "upload") -> DocumentInfo:
    return DocumentInfo(
        id=doc_id,
        title=f"Document {doc_id}",
        source=source,
        file_type="txt",
        authors="",
        published=None,
        arxiv_id=None,
        n_words=n_words,
        n_pages=None,
        n_entities=0,
        added_at="2026-01-01",
    )


def _add(service: RealService, tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    report = service.add_files([path])
    assert not report.errors and len(report.added) == 1
    return report.added[0].id


def test_stats_basic_numbers() -> None:
    stats = compute_stats(
        [_info(1, 100), _info(2, 200, "arxiv"), _info(3, 300, "upload")],
        [("neural", 9), ("model", 6)],
        {"ORG": 5, "PERSON": 2},
    )
    assert stats.n_docs == 3
    assert stats.n_words_total == 600
    assert (stats.words_min, stats.words_max, stats.words_mean) == (100, 300, 200.0)
    assert stats.doc_lengths == [100, 200, 300]
    assert stats.source_counts == {"upload": 2, "arxiv": 1}
    assert stats.label_counts == {"ORG": 5, "PERSON": 2}
    assert stats.top_terms == [("neural", 9), ("model", 6)]


def test_stats_empty_db() -> None:
    stats = compute_stats([], [], {})
    assert stats.n_docs == stats.n_words_total == stats.words_min == stats.words_max == 0
    assert stats.words_mean == 0.0
    assert stats.doc_lengths == stats.top_terms == []
    assert stats.label_counts == stats.source_counts == {}


def test_empty_corpus_discards_stale_supplied_counts() -> None:
    stats = compute_stats([], [("stale", 4)], {"PERSON": 2})
    assert stats.top_terms == []
    assert stats.label_counts == {}


def test_stats_single_document_and_inputs_unchanged() -> None:
    docs = [_info(1, 17)]
    terms = [("retrieval", 3)]
    labels = {"ORG": 1}
    stats = compute_stats(docs, terms, labels)
    assert (stats.words_min, stats.words_max, stats.words_mean) == (17, 17, 17.0)
    assert stats.source_counts == {"upload": 1}
    terms.append(("added_later", 1))
    labels["GPE"] = 2
    docs.clear()
    assert stats.doc_lengths == [17]
    assert stats.top_terms == [("retrieval", 3)]
    assert stats.label_counts == {"ORG": 1}


def test_service_stats_empty_db(service: RealService) -> None:
    stats = service.stats()
    assert stats == compute_stats([], [], {})


def test_service_stats_top_terms_without_stopwords(
    service: RealService, tmp_path: Path,
) -> None:
    _add(service, tmp_path, "paper.txt", "The and of in neural retrieval retrieval systems at Google. " * 7)
    stats = service.stats()
    assert stats.n_docs == 1
    assert stats.n_words_total == stats.doc_lengths[0]
    assert len(stats.top_terms) <= 20
    frequencies = dict(stats.top_terms)
    assert frequencies["retrieval"] == 14
    assert "the" not in frequencies and "of" not in frequencies and "and" not in frequencies
    assert stats.source_counts == {"upload": 1}
    assert stats.label_counts.get("ORG", 0) >= 1
    assert stats.top_terms == service.tfidf_searcher.top_terms(20)


def test_service_stats_rebuild_after_delete(service: RealService, tmp_path: Path) -> None:
    a = _add(service, tmp_path, "a.txt", "Google neural retrieval engineering models. " * 8)
    b = _add(service, tmp_path, "b.txt", "London biological studies of proteins and enzymes. " * 8)
    before = service.stats()
    assert before.n_docs == 2
    assert before.source_counts == {"upload": 2}
    assert "biological" in dict(before.top_terms)
    service.delete_document(b)
    after = service.stats()
    assert after.n_docs == 1
    assert after.words_min == after.words_max == service.get_document(a).info.n_words
    assert "biological" not in dict(after.top_terms)
    service.delete_document(a)
    assert service.stats() == compute_stats([], [], {})


def test_stats_loaded_from_existing_db(service: RealService, tmp_path: Path, nlp) -> None:
    from edt.config import load_settings
    from conftest import FakeEmbedder

    _add(service, tmp_path, "research.txt", "Google researchers improve retrieval and language models. " * 8)
    previous = service.stats()
    # Wczytaj od nowa istniejącą SQLite — bez ponownego importowania dokumentu.
    reopened = RealService(service.settings, nlp=nlp, embedder=FakeEmbedder())
    try:
        assert reopened.stats() == previous
    finally:
        reopened.close()


def test_stats_label_counts_only_spacy(service: RealService, tmp_path: Path) -> None:
    doc_id = _add(service, tmp_path, "company.txt", "Google builds better retrieval engines in London. " * 8)
    before = service.stats().label_counts
    assert before.get("ORG", 0) > 0
    # HF-owe wyniki (gdyby ktoś zapisał je w bazie) nie mogą wpływać na agregację.
    with service.db._lock:
        service.db._conn.execute(
            "INSERT INTO entities (doc_id, text, label, lemma_key, start_char, end_char, model) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (doc_id, "Google", "MISC", "google", 0, 6, "hf"),
        )
        service.db._conn.commit()
    assert service.stats().label_counts == before


def test_stats_source_counts_include_arxiv(service: RealService, tmp_path: Path) -> None:
    _add(service, tmp_path, "upload.txt", "University research evaluates a neural retrieval system. " * 8)
    path = tmp_path / "arxiv.txt"
    path.write_text("A scientific publication describes dense language models. " * 8, encoding="utf-8")
    service._ingest(path, meta_override={"source": "arxiv", "arxiv_id": "2412.01234"})
    service._on_corpus_changed()
    assert service.stats().source_counts == {"upload": 1, "arxiv": 1}


def test_gui_empty_state_and_recovery() -> None:
    """Sprawdzenie logiki widoku bez tworzenia okna Tk (działa też w CI)."""
    from edt.gui.stats_tab import StatsTab

    class TextVar:
        value = ""

        def set(self, value: str) -> None:
            self.value = value

    class DummyCanvas:
        calls = 0

        def draw_idle(self) -> None:
            self.calls += 1

    view = SimpleNamespace(figure=Figure(), summary_var=TextVar(), canvas=DummyCanvas())
    StatsTab.show(view, compute_stats([], [], {}))
    assert "Brak danych" in view.summary_var.value
    assert len(view.figure.axes) == 1
    assert not view.figure.axes[0].axison
    assert view.canvas.calls == 1

    StatsTab.show(view, compute_stats([_info(1, 70)], [("language", 10)], {"ORG": 2}))
    assert "Dokumenty: 1" in view.summary_var.value
    assert len(view.figure.axes) == 3
    assert view.canvas.calls == 2
