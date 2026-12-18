"""Task 8: import arXiv z klientem zastępczym — bez sieci ani HF."""

from __future__ import annotations

import io
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import fitz
import pytest

from edt.ingest.arxiv_client import ArxivClient, ArxivPaper
from edt.service import RealService


def paper(paper_id: str) -> ArxivPaper:
    return ArxivPaper(
        arxiv_id=paper_id,
        title=f"Research results {paper_id}",
        authors=["Alice Smith", "Bob Jones"],
        published="2026-01-15",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
    )


class FakeArxivClient:
    def __init__(self, source_pdf: Path, papers: list[ArxivPaper] | None = None):
        self.source_pdf = source_pdf
        self.papers = papers if papers is not None else [paper("2601.00001"), paper("2601.00002"), paper("2601.00003")]
        self.fail_search = False
        self.fail_ids: set[str] = set()
        self.downloaded: list[str] = []
        self.search_calls: list[tuple[str, int]] = []

    def search(self, query: str, max_results: int) -> list[ArxivPaper]:
        self.search_calls.append((query, max_results))
        if self.fail_search:
            raise ConnectionError("503 service unavailable")
        return self.papers[:max_results]

    def download(self, item: ArxivPaper, dest_dir: Path) -> Path:
        self.downloaded.append(item.arxiv_id)
        if item.arxiv_id in self.fail_ids:
            raise ConnectionError("Connection reset by peer")
        dest_dir.mkdir(parents=True, exist_ok=True)
        destination = dest_dir / f"{item.arxiv_id}.pdf"
        # Unikalne metadane powodują różne SHA-256 pomimo tej samej treści.
        with fitz.open(self.source_pdf) as pdf:
            metadata = dict(pdf.metadata)
            metadata["title"] = item.title
            pdf.set_metadata(metadata)
            pdf.save(destination)
        return destination


@pytest.fixture
def fake_arxiv(sample_pdf: Path) -> FakeArxivClient:
    return FakeArxivClient(sample_pdf)


def test_import_uses_api_metadata(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    service.arxiv = fake_arxiv
    result = service.import_arxiv("retrieval", 1)
    assert len(result.added) == 1 and not result.errors and not result.skipped
    info = result.added[0]
    assert info.title == "Research results 2601.00001"
    assert info.authors == "Alice Smith, Bob Jones"
    assert info.published == "2026-01-15"
    assert info.arxiv_id == "2601.00001"
    assert info.source == "arxiv" and info.file_type == "pdf"
    assert service.db.exists(arxiv_id="2601.00001")
    assert len(service.db.all_chunks()) >= 1
    assert service.get_document(info.id).entities
    assert len(list(service.settings.files_dir.glob("*.pdf"))) == 1


def test_import_skips_existing_arxiv_id_without_downloading_again(
    service: RealService, fake_arxiv: FakeArxivClient
) -> None:
    service.arxiv = fake_arxiv
    first = service.import_arxiv("test", 1)
    second = service.import_arxiv("test", 1)
    assert len(first.added) == 1
    assert second.added == [] and second.skipped == ["2601.00001"]
    assert not second.errors
    assert fake_arxiv.downloaded == ["2601.00001"]
    assert len(service.list_documents()) == 1


def test_network_error_mid_batch_keeps_other_documents(
    service: RealService, fake_arxiv: FakeArxivClient
) -> None:
    fake_arxiv.fail_ids.add("2601.00002")
    service.arxiv = fake_arxiv
    progress: list[tuple[int, int, str]] = []
    report = service.import_arxiv("query", 3, lambda d, t, msg: progress.append((d, t, msg)))
    assert [doc.arxiv_id for doc in report.added] == ["2601.00001", "2601.00003"]
    assert len(report.errors) == 1 and report.errors[0][0] == "2601.00002"
    assert "Connection reset" in report.errors[0][1]
    assert len(service.list_documents()) == 2
    assert [(d, t) for d, t, _ in progress] == [(1, 3), (2, 3), (3, 3)]
    assert any("Błąd" in m for _, _, m in progress)


def test_search_failure_reported(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    fake_arxiv.fail_search = True
    service.arxiv = fake_arxiv
    report = service.import_arxiv("retrieval", 10)
    assert not report.added and not report.skipped
    assert report.errors and "arXiv niedostępny" in report.errors[0][1]
    assert service.list_documents() == []


def test_max_results_clamped_and_query_trimmed(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    service.arxiv = fake_arxiv
    service.import_arxiv("  retrieval  ", 200)
    assert fake_arxiv.search_calls == [("retrieval", 100)]
    service.import_arxiv("test", -7)
    assert fake_arxiv.search_calls[-1] == ("test", 1)


def test_blank_query_returns_error_without_network(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    service.arxiv = fake_arxiv
    report = service.import_arxiv(" \t ", 10)
    assert not report.added and report.errors
    assert fake_arxiv.search_calls == []


def test_empty_search_result_no_error(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    fake_arxiv.papers = []
    service.arxiv = fake_arxiv
    progress = []
    report = service.import_arxiv("unlikelyquery", 10, lambda *x: progress.append(x))
    assert report.added == report.skipped == report.errors == []
    assert progress == []


def test_repeated_id_in_same_search_is_skipped(service: RealService, fake_arxiv: FakeArxivClient) -> None:
    fake_arxiv.papers = [paper("2601.00001"), paper("2601.00001")]
    service.arxiv = fake_arxiv
    report = service.import_arxiv("query", 10)
    assert len(report.added) == 1
    assert report.skipped == ["2601.00001"]
    assert fake_arxiv.downloaded == ["2601.00001"]


def test_changed_hook_only_for_added_documents(service: RealService, fake_arxiv: FakeArxivClient, monkeypatch) -> None:
    fake_arxiv.fail_ids.add("2601.00002")
    service.arxiv = fake_arxiv
    calls: list[int] = []
    monkeypatch.setattr(service, "_on_corpus_changed", lambda: calls.append(1))
    service.import_arxiv("query", 3)
    assert len(calls) == 2


def test_client_search_uses_v4_api_and_removes_version(monkeypatch) -> None:
    observed: dict = {}

    class Author:
        def __init__(self, name: str):
            self.name = name

    class Result:
        title = "  Deep  Learning   from  Documents  "
        authors = [Author("A. Smith"), Author("B. Jones")]
        published = datetime(2026, 2, 4, tzinfo=timezone.utc)
        pdf_url = "https://arxiv.org/pdf/2602.00123v3"
        def get_short_id(self):
            return "2602.00123v3"

    class Client:
        def __init__(self, **kwargs):
            observed["client"] = kwargs
        def results(self, search):
            observed["search_obj"] = search
            return iter([Result()])

    def make_search(**kwargs):
        observed["search"] = kwargs
        return object()

    monkeypatch.setitem(
        sys.modules,
        "arxiv",
        types.SimpleNamespace(Client=Client, Search=make_search, SortCriterion=types.SimpleNamespace(Relevance="relevance")),
    )
    found = ArxivClient().search("retrieval", 12)
    assert observed["client"] == {"page_size": 50, "delay_seconds": 3, "num_retries": 3}
    assert observed["search"] == {"query": "retrieval", "max_results": 12, "sort_by": "relevance"}
    assert found == [ArxivPaper("2602.00123", "Deep Learning from Documents", ["A. Smith", "B. Jones"], "2026-02-04", "https://arxiv.org/pdf/2602.00123v3")]


def test_client_download_uses_https_and_writes_complete_pdf(tmp_path: Path, monkeypatch) -> None:
    import edt.ingest.arxiv_client as module
    seen = []

    class Response(io.BytesIO):
        pass

    def fake_open(request, timeout):
        seen.append((request.full_url, timeout))
        return Response(b"%PDF-1.7\nFake PDF content\n")

    monkeypatch.setattr(module, "urlopen", fake_open)
    target = ArxivClient().download(ArxivPaper("hep-th/9901001", "T", [], "2020-01-01", "http://arxiv.org/pdf/hep-th/9901001"), tmp_path)
    assert target.name == "hep-th_9901001.pdf"
    assert target.read_bytes() == b"%PDF-1.7\nFake PDF content\n"
    assert seen == [("https://arxiv.org/pdf/hep-th/9901001", 60)]
    assert not list(tmp_path.glob("*.part"))


def test_client_download_failure_removes_partial(tmp_path: Path, monkeypatch) -> None:
    import edt.ingest.arxiv_client as module

    class BrokenResponse:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
        def read(self, size):
            raise ConnectionResetError("disconnected")

    monkeypatch.setattr(module, "urlopen", lambda *a, **k: BrokenResponse())
    with pytest.raises(ConnectionResetError):
        ArxivClient().download(paper("2601.00001"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_client_rejects_non_arxiv_urls(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="Nieprawidłowy adres"):
        ArxivClient().download(ArxivPaper("2601.00001", "X", [], "2020-01-01", "file:///etc/passwd"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_import_corrupted_pdf_does_not_prevent_later_documents(
    service: RealService, fake_arxiv: FakeArxivClient, monkeypatch
) -> None:
    original_download = fake_arxiv.download
    def damaged_download(item: ArxivPaper, dest_dir: Path) -> Path:
        if item.arxiv_id == "2601.00002":
            result = dest_dir / "damaged.pdf"
            result.write_bytes(b"not a PDF")
            return result
        return original_download(item, dest_dir)
    fake_arxiv.download = damaged_download
    service.arxiv = fake_arxiv
    report = service.import_arxiv("query", 3)
    assert len(report.added) == 2
    assert len(report.errors) == 1 and report.errors[0][0] == "2601.00002"
    assert len(service.list_documents()) == 2
