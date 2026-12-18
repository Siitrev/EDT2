"""Task 7: import lokalnych dokumentów przez RealService, SQLite i spaCy."""

from __future__ import annotations

from pathlib import Path

import pytest

from edt.models import AddReport, SearchMethod
from edt.service import RealService


def _sample_txt(path: Path) -> Path:
    path.write_text(
        "Alice Smith studied neural networks at Google in London. "
        "Transformers are useful for information retrieval and NLP. "
        "BERT encodes textual information to improve ranking. "
        "The evaluation includes scientific documents and neural systems.\n\n"
        "This is a longer English test document about dense passage retrieval.",
        encoding="utf-8",
    )
    return path


def test_add_txt_and_pdf_listed(service: RealService, sample_pdf: Path, tmp_path: Path) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    report = service.add_files([txt, sample_pdf])
    assert len(report.added) == 2
    assert report.skipped == [] and report.errors == []
    docs = service.list_documents()
    assert len(docs) == 2
    assert {d.file_type for d in docs} == {"txt", "pdf"}
    assert all(d.source == "upload" and d.n_words > 0 for d in docs)
    assert next(d for d in docs if d.file_type == "pdf").n_pages == 2


def test_add_same_file_twice_skipped(service: RealService, tmp_path: Path) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    first = service.add_files([txt])
    second = service.add_files([txt])
    assert len(first.added) == 1
    assert second.added == [] and second.skipped == ["article.txt"] and second.errors == []
    assert len(service.list_documents()) == 1
    assert len(list(service.settings.files_dir.iterdir())) == 1


def test_add_identical_content_under_another_filename_is_skipped(service: RealService, tmp_path: Path) -> None:
    first = _sample_txt(tmp_path / "first.txt")
    second = tmp_path / "second.txt"
    second.write_bytes(first.read_bytes())
    report = service.add_files([first, second])
    assert len(report.added) == 1
    assert report.skipped == ["second.txt"]
    assert len(service.db.all_chunks()) >= 1


def test_batch_continues_after_bad_file(
    service: RealService, scanned_pdf: Path, tmp_path: Path
) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    report = service.add_files([scanned_pdf, txt])
    assert len(report.added) == 1
    assert len(report.errors) == 1
    assert report.errors[0][0] == "scanned.pdf"
    assert "Brak tekstu" in report.errors[0][1]
    assert len(service.list_documents()) == 1
    assert len(list(service.settings.files_dir.iterdir())) == 1


def test_batch_handles_empty_unsupported_and_missing_files(service: RealService, tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    unsupported = tmp_path / "table.csv"
    unsupported.write_text("x,y", encoding="utf-8")
    missing = tmp_path / "missing.txt"
    good = _sample_txt(tmp_path / "good.txt")
    report = service.add_files([empty, unsupported, missing, good])
    assert len(report.added) == 1
    assert len(report.errors) == 3
    assert {name for name, _ in report.errors} == {"empty.txt", "table.csv", "missing.txt"}


def test_delete_removes_doc_and_file(service: RealService, tmp_path: Path) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    info = service.add_files([txt]).added[0]
    assert len(list(service.settings.files_dir.iterdir())) == 1
    stored = list(service.settings.files_dir.iterdir())[0]
    assert stored.read_bytes() == txt.read_bytes()
    service.delete_document(info.id)
    assert service.list_documents() == []
    assert not stored.exists()
    assert service.db.all_chunks() == [] and service.db.entities() == []
    assert txt.exists()  # nie usuwamy oryginału użytkownika


def test_get_document_has_entities_with_valid_offsets(service: RealService, sample_pdf: Path) -> None:
    info = service.add_files([sample_pdf]).added[0]
    doc = service.get_document(info.id)
    assert doc.info == info
    assert doc.entities
    assert all(doc.text[entity.start:entity.end] == entity.text for entity in doc.entities)
    assert "References" not in doc.text
    assert any(entity.label in {"PERSON", "ORG", "GPE"} for entity in doc.entities)
    assert info.n_entities == len(doc.entities)
    assert service.db.all_chunks()
    assert service.db.all_docs_lemmas("all")[0][1]


def test_progress_called_per_file(service: RealService, scanned_pdf: Path, tmp_path: Path) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    progress: list[tuple[int, int, str]] = []
    report = service.add_files([txt, txt, scanned_pdf], lambda done, total, msg: progress.append((done, total, msg)))
    assert len(report.added) == 1 and len(report.skipped) == 1 and len(report.errors) == 1
    assert [(done, total) for done, total, _ in progress] == [(1, 3), (2, 3), (3, 3)]
    assert all(msg for _, _, msg in progress)


def test_add_report_empty_batch(service: RealService) -> None:
    report = service.add_files([])
    assert report == AddReport(added=[], skipped=[], errors=[])


def test_persistent_database_after_reopen(service: RealService, tmp_path: Path) -> None:
    txt = _sample_txt(tmp_path / "article.txt")
    info = service.add_files([txt]).added[0]
    fresh = RealService(service.settings, nlp=service.nlp)
    try:
        assert fresh.get_document(info.id).text == service.get_document(info.id).text
        assert fresh.list_documents() == service.list_documents()
    finally:
        fresh.close()


def test_real_service_pending_search_methods_not_fake(service: RealService) -> None:
    assert service.list_documents() == []
    assert service.stats().n_docs == 0
    assert service.top_entities(["ORG", "PERSON"], 10) == {"ORG": [], "PERSON": []}
    assert service.search("test", SearchMethod.KEYWORD) == []
    assert service.search("test", SearchMethod.TFIDF) == []
    assert service.search("test", SearchMethod.SEMANTIC) == []
    comparison = service.compare("test")
    assert comparison.rows == []
    assert set(comparison.hits) == set(SearchMethod)
    assert all(value == 0 for value in comparison.overlap.values())
    assert all(value == 0.0 for value in comparison.jaccard.values())


def test_on_corpus_changed_called_for_add_and_delete(service: RealService, tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(service, "_on_corpus_changed", lambda: calls.append(1))
    txt = _sample_txt(tmp_path / "article.txt")
    info = service.add_files([txt]).added[0]
    assert len(calls) == 1
    service.delete_document(info.id)
    assert len(calls) == 2


def test_failed_database_insert_removes_new_copy(service: RealService, tmp_path: Path, monkeypatch) -> None:
    txt = _sample_txt(tmp_path / "article.txt")

    def fail_insert(*_args, **_kwargs):
        raise OSError("Błąd dysku")

    monkeypatch.setattr(service.db, "insert_document", fail_insert)
    report = service.add_files([txt])
    assert len(report.errors) == 1 and "Błąd dysku" in report.errors[0][1]
    assert service.list_documents() == []
    assert list(service.settings.files_dir.iterdir()) == []
    assert txt.is_file()


def test_meta_override_is_stored(service: RealService, sample_pdf: Path) -> None:
    info = service._ingest(sample_pdf, meta_override={
        "title": "Paper imported from arXiv", "authors": "A. Smith", "published": "2026-01-01",
        "arxiv_id": "2601.01234", "source": "arxiv",
    })
    assert info.title == "Paper imported from arXiv"
    assert info.authors == "A. Smith"
    assert info.published == "2026-01-01"
    assert info.arxiv_id == "2601.01234"
    assert info.source == "arxiv"
    assert service.db.exists(arxiv_id="2601.01234")
