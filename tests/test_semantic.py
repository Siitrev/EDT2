"""Task 11: model E5 (mock), trwałe embeddingi i ranking semantyczny."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edt.models import EntityFilter, SearchMethod
from edt.search import semantic
from edt.search.semantic import E5Embedder, SemanticSearcher
from edt.service import RealService
from conftest import FakeEmbedder


def _add(service: RealService, tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    report = service.add_files([path])
    assert not report.errors and len(report.added) == 1
    return report.added[0].id


def test_doc_score_is_max_chunk() -> None:
    searcher = SemanticSearcher()
    searcher.load(
        chunk_ids=np.array([11, 12, 21]),
        doc_ids=np.array([1, 1, 2]),
        matrix=np.array([[0, 1], [1, 0], [.8, .6]], dtype=np.float32),
        texts=["foo", "best", "other"],
    )
    result = searcher.search(np.array([1, 0], dtype=np.float32))
    assert [doc for doc, _, _ in result] == [1, 2]
    assert result[0][2] == 12
    assert result[0][1] == pytest.approx(1.0)
    assert result[1][1] == pytest.approx(0.8)
    assert [doc for doc, _, _ in searcher.search(np.array([1, 0]), doc_ids={2})] == [2]
    assert searcher.search(np.array([1, 0]), doc_ids=set()) == []


def test_ingest_stores_embeddings_float32(service: RealService, tmp_path: Path) -> None:
    doc_id = _add(service, tmp_path, "paper.txt", "Neural retrieval models improve search results for research papers. " * 5)
    chunks = [c for c in service.db.all_chunks() if c.doc_id == doc_id]
    assert chunks
    assert all(c.embedding is not None and c.embedding.dtype == np.float32 for c in chunks)
    assert all(c.embedding.shape == (64,) for c in chunks)
    assert all(np.linalg.norm(c.embedding) == pytest.approx(1.0) for c in chunks)
    assert len(service.semantic_searcher.chunk_ids) == len(chunks)


def test_ensure_embeddings_backfills_null(service: RealService, tmp_path: Path) -> None:
    _add(service, tmp_path, "old.txt", "This scientific article discusses document retrieval and language models. " * 6)
    with service.db._lock, service.db._conn:
        service.db._conn.execute("UPDATE chunks SET embedding = NULL")
    service._on_corpus_changed()
    assert service.semantic_searcher.search(np.ones(64, dtype=np.float32)) == []
    previous_calls = service.embedder.passage_calls
    service.ensure_embeddings()
    assert service.embedder.passage_calls == previous_calls + 1
    assert all(c.embedding is not None for c in service.db.all_chunks())
    assert len(service.semantic_searcher.chunk_ids) == len(service.db.all_chunks())
    # Drugie wywołanie nie powinno ponownie uruchamiać modelu.
    service.ensure_embeddings()
    assert service.embedder.passage_calls == previous_calls + 1


def test_empty_query_and_empty_index(service: RealService) -> None:
    previous = service.embedder.query_calls
    assert service.search("", SearchMethod.SEMANTIC) == []
    assert service.search("   ", SearchMethod.SEMANTIC) == []
    assert service.search("some paper", SearchMethod.SEMANTIC) == []
    assert service.embedder.query_calls == previous
    assert SemanticSearcher().search(np.ones(64)) == []
    assert SemanticSearcher().search(np.zeros(64)) == []


def test_delete_removes_vectors(service: RealService, tmp_path: Path) -> None:
    first = _add(service, tmp_path, "alpha.txt", "Neural networks are used in retrieval systems. " * 6)
    second = _add(service, tmp_path, "beta.txt", "Quantum physics includes measurements and scientific models. " * 6)
    assert len(service.semantic_searcher.chunk_ids) >= 2
    service.delete_document(first)
    hits = service.search("neural networks", SearchMethod.SEMANTIC)
    assert all(hit.doc_id != first for hit in hits)
    assert all(doc == second for doc in service.semantic_searcher.doc_ids)
    service.delete_document(second)
    assert service.search("neural networks", SearchMethod.SEMANTIC) == []
    assert service.semantic_searcher.matrix.shape == (0, 0)


def test_entity_filter_applies(service: RealService, tmp_path: Path) -> None:
    google = _add(service, tmp_path, "google.txt", "Google researches neural retrieval systems and search engines. " * 5)
    person = _add(service, tmp_path, "alice.txt", "Alice Smith studies neural retrieval and document searches. " * 5)
    all_hits = service.search("retrieval", SearchMethod.SEMANTIC)
    assert {hit.doc_id for hit in all_hits} == {google, person}
    org = service.search("retrieval", SearchMethod.SEMANTIC, entity_filter=EntityFilter(label="ORG"))
    assert [hit.doc_id for hit in org] == [google]
    person_hits = service.search("retrieval", SearchMethod.SEMANTIC, entity_filter=EntityFilter(lemma_key="alice smith", label="PERSON"))
    assert [hit.doc_id for hit in person_hits] == [person]
    assert service.search("retrieval", SearchMethod.SEMANTIC, entity_filter=EntityFilter(label="EVENT")) == []


def test_e5_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    init_args: list[tuple[str, str]] = []

    class MockSentenceTransformer:
        def __init__(self, model_name: str, device: str):
            init_args.append((model_name, device))

        def encode(self, texts: list[str], **kwargs):
            calls.append((list(texts), kwargs))
            return np.tile(np.array([[.6, .8]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(semantic, "SentenceTransformer", MockSentenceTransformer)
    emb = E5Embedder("intfloat/multilingual-e5-base", device="cpu")
    assert len(init_args) == 0  # lazy model load
    a = emb.encode_queries(["neural models"])
    b = emb.encode_passages(["A paper about neural models"])
    assert init_args == [("intfloat/multilingual-e5-base", "cpu")]
    assert [c[0] for c in calls] == [
        ["query: neural models"], ["passage: A paper about neural models"],
    ]
    assert all(c[1]["normalize_embeddings"] is True for c in calls)
    assert all(c[1]["batch_size"] == 32 for c in calls)
    assert a.dtype == np.float32 and b.dtype == np.float32
    assert np.allclose(a, b)


def test_reopen_uses_cached_embeddings(service: RealService, tmp_path: Path) -> None:
    doc_id = _add(service, tmp_path, "paper.txt", "Our semantic search applies representations to scientific documents. " * 5)
    new_embedder = FakeEmbedder()
    reopened = RealService(service.settings, nlp=service.nlp, embedder=new_embedder)
    try:
        assert new_embedder.passage_calls == 0  # nie przelicza zapisanych embeddingów
        hits = reopened.search("scientific documents", SearchMethod.SEMANTIC)
        assert hits and hits[0].doc_id == doc_id
        assert new_embedder.query_calls == 1
        assert new_embedder.passage_calls == 0
    finally:
        reopened.close()


def test_semantic_snippet_best_chunk(service: RealService, tmp_path: Path) -> None:
    words = ["ordinary"] * 310 + ["quasar"] * 40 + ["astronomy"] * 100
    doc_id = _add(service, tmp_path, "long.txt", " ".join(words))
    hits = service.search("quasar astronomy", SearchMethod.SEMANTIC, top_k=1)
    assert len(hits) == 1 and hits[0].doc_id == doc_id
    chunks = {c.id: c.text for c in service.db.all_chunks()}
    vec = service.embedder.encode_queries(["quasar astronomy"])[0]
    chunk_id = service.semantic_searcher.search(vec)[0][2]
    assert hits[0].snippet == chunks[chunk_id][:300].strip()
    assert len(hits[0].snippet) <= 300


def test_query_zero_vector_returns_empty() -> None:
    index = SemanticSearcher()
    index.load(np.array([1]), np.array([3]), np.array([[1.0, 0.0]], dtype=np.float32), ["one"])
    assert index.search(np.zeros(2, dtype=np.float32)) == []
    assert index.search(np.array([np.nan, 0], dtype=np.float32)) == []
    assert index.search(np.array([1, 0, 0], dtype=np.float32)) == []


def test_model_not_loaded_on_empty_start(tmp_path: Path, nlp):
    from edt.config import load_settings
    app = RealService(load_settings(tmp_path / "data"), nlp=nlp)
    try:
        assert isinstance(app.embedder, E5Embedder)
        assert app.embedder._model is None
        assert app.search("some search", SearchMethod.SEMANTIC) == []
        assert app.embedder._model is None
    finally:
        app.close()


def test_e5_cuda_oom_reduces_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    class MockSentenceTransformer:
        def __init__(self, _name: str, device: str):
            assert device == "cuda"

        def encode(self, texts: list[str], **kwargs):
            seen.append(kwargs["batch_size"])
            if kwargs["batch_size"] > 8:
                raise RuntimeError("CUDA out of memory")
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(semantic, "SentenceTransformer", MockSentenceTransformer)
    model = E5Embedder("intfloat/multilingual-e5-base", device="cuda")
    result = model.encode_passages(["A passage"])
    assert seen == [32, 16, 8]
    assert result.shape == (1, 2)
    assert model.device == "cuda"
