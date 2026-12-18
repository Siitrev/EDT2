from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol

import numpy as np

from edt.config import Settings
from edt.ingest.arxiv_client import ArxivClient
from edt.ingest.chunker import make_chunks
from edt.ingest.extract import ExtractionError, extract
from edt.models import (
    AddReport,
    ComparisonResult,
    CorpusStats,
    Document,
    DocumentInfo,
    EntityFilter,
    EntityOccurrence,
    EntitySummary,
    NerComparison,
    ProgressFn,
    SearchHit,
    SearchMethod,
)
from edt.nlp.pipeline import NlpPipeline
from edt.nlp.hf_ner import HfNer, compare_ner as compare_ner_mentions
from edt.search.keyword import KeywordSearcher
from edt.search.compare import compare_rankings
from edt.search.query import has_content
from edt.search.semantic import E5Embedder, Embedder, SemanticSearcher
from edt.search.tfidf import TfidfSearcher
from edt.storage.db import ChunkRow, Database, NewDocumentRow
from edt.stats import compute_stats


class AppService(Protocol):
    def list_documents(self) -> list[DocumentInfo]: ...

    def get_document(self, doc_id: int) -> Document: ...

    def add_files(self, paths: list[Path], progress: ProgressFn | None = None) -> AddReport: ...

    def import_arxiv(self, query: str, max_results: int, progress: ProgressFn | None = None) -> AddReport: ...

    def delete_document(self, doc_id: int) -> None: ...

    def search(
        self,
        query: str,
        method: SearchMethod,
        top_k: int = 10,
        entity_filter: EntityFilter | None = None,
        lemma_mode: bool = True,
    ) -> list[SearchHit]: ...

    def compare(
        self,
        query: str,
        top_k: int = 10,
        entity_filter: EntityFilter | None = None,
        lemma_mode: bool = True,
    ) -> ComparisonResult: ...

    def entity_labels(self) -> list[str]: ...

    def list_entities(
        self, label: str | None = None, text_query: str | None = None, limit: int = 500
    ) -> list[EntitySummary]: ...

    def documents_with_entity(self, lemma_key: str, label: str) -> list[EntityOccurrence]: ...

    def top_entities(self, labels: list[str], n: int = 10) -> dict[str, list[EntitySummary]]: ...

    def compare_ner(self, doc_id: int) -> NerComparison: ...

    def stats(self) -> CorpusStats: ...


class _AlreadyImported(Exception):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RealService:
    def __init__(
        self, settings: Settings, nlp: NlpPipeline | None = None,
        arxiv: ArxivClient | None = None, embedder: Embedder | None = None,
        hf_ner: HfNer | None = None,
    ) -> None:
        self.settings = settings
        self.settings.files_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.db_path, files_dir=settings.files_dir)
        self.nlp = nlp if nlp is not None else NlpPipeline(settings.spacy_model)
        self.arxiv = arxiv if arxiv is not None else ArxivClient()
        self.hf_ner = hf_ner if hf_ner is not None else HfNer(settings.hf_ner_model)
        self.keyword_searcher = KeywordSearcher(self.db, self.nlp)
        self.tfidf_searcher = TfidfSearcher()
        self.semantic_searcher = SemanticSearcher()
        self.embedder: Embedder = embedder if embedder is not None else E5Embedder(settings.embed_model)
        self._on_corpus_changed()

    def initialize_models(self) -> None:
        _ = self.nlp.nlp
        self.ensure_embeddings()

    def close(self) -> None:
        self.db.close()

    def list_documents(self) -> list[DocumentInfo]:
        return self.db.list_documents()

    def get_document(self, doc_id: int) -> Document:
        return self.db.get_document(doc_id)

    def _on_corpus_changed(self) -> None:
        docs = self.db.all_docs_lemmas("filtered")
        all_chunks = self.db.all_chunks()
        chunks = [
            (chunk.id, chunk.doc_id, chunk.lemmas_filtered)
            for chunk in all_chunks
            if chunk.id is not None and chunk.doc_id is not None
        ]
        self.tfidf_searcher.fit(docs, chunks)
        ready = [
            chunk for chunk in all_chunks
            if chunk.id is not None and chunk.doc_id is not None and chunk.embedding is not None
        ]
        if ready:
            dims = {int(chunk.embedding.size) for chunk in ready}
            if len(dims) != 1:
                raise ValueError("Baza zawiera embeddingi o różnych wymiarach")
            matrix = np.stack([chunk.embedding for chunk in ready]).astype(np.float32)
        else:
            matrix = np.empty((0, 0), dtype=np.float32)
        self.semantic_searcher.load(
            np.array([chunk.id for chunk in ready], dtype=np.int64),
            np.array([chunk.doc_id for chunk in ready], dtype=np.int64),
            matrix,
            [chunk.text for chunk in ready],
        )

    def ensure_embeddings(self) -> None:
        pending = [chunk for chunk in self.db.all_chunks() if chunk.embedding is None]
        if not pending:
            return
        for offset in range(0, len(pending), 32):
            batch = pending[offset:offset + 32]
            vectors = self._encode_passages([chunk.text for chunk in batch])
            self.db.set_embeddings([
                (chunk.id, vectors[i]) for i, chunk in enumerate(batch) if chunk.id is not None
            ])
        self._on_corpus_changed()

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self.embedder.encode_passages(texts), dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
                or vectors.shape[1] == 0 or not np.all(np.isfinite(vectors))):
            raise ValueError("Embedder zwrócił nieprawidłowe wektory pasaży")
        return vectors

    def _copy_path(self, source: Path, sha256: str) -> Path:
        name = source.name
        for width in (8, 12, 16, 32, 64):
            target = self.settings.files_dir / f"{sha256[:width]}_{name}"
            if not target.exists():
                return target
            if target.is_file() and _sha256(target) == sha256:
                return target
        raise OSError(f"Nie można znaleźć bezpiecznej nazwy kopii dla {name}")

    def _ingest(self, path: Path, meta_override: dict | None = None) -> DocumentInfo:
        path = Path(path)
        meta = meta_override or {}
        digest = _sha256(path)
        if self.db.exists(sha256=digest, arxiv_id=meta.get("arxiv_id")):
            raise _AlreadyImported(f"Dokument już istnieje: {path.name}")

        raw = extract(path, strip_references=self.settings.strip_references)
        text = raw.text
        chunks = make_chunks(text, words=self.settings.chunk_words, stride=self.settings.chunk_stride)
        analysis = self.nlp.analyze(text, chunks)
        if len(analysis.chunk_lemmas) != len(chunks):
            raise ValueError("NLP zwróciło nieprawidłową liczbę fragmentów")

        vectors = self._encode_passages([chunk.text for chunk in chunks])
        prepared_chunks = [
            ChunkRow(
                idx=chunk.idx,
                start_char=chunk.start,
                end_char=chunk.end,
                text=chunk.text,
                lemmas_all=analysis.chunk_lemmas[i][0],
                lemmas_filtered=analysis.chunk_lemmas[i][1],
                embedding=vectors[i],
            )
            for i, chunk in enumerate(chunks)
        ]
        destination = self._copy_path(path, digest)
        made_copy = not destination.exists()
        if made_copy:
            try:
                shutil.copy2(path, destination)
            except Exception:
                destination.unlink(missing_ok=True)
                raise

        try:
            new = NewDocumentRow(
                title=str(meta.get("title") or raw.title),
                source=str(meta.get("source") or "upload"),
                file_type=raw.file_type,
                authors=str(meta.get("authors") if meta.get("authors") is not None else raw.authors),
                published=meta.get("published"),
                arxiv_id=meta.get("arxiv_id"),
                file_path=str(destination.resolve()),
                sha256=digest,
                n_words=len(re.findall(r"\S+", text)),
                n_pages=raw.n_pages,
                text=text,
                lemmas_all=analysis.lemmas_all,
                lemmas_filtered=analysis.lemmas_filtered,
            )
            doc_id = self.db.insert_document(new, prepared_chunks, analysis.entities)
        except Exception:
            if made_copy:
                destination.unlink(missing_ok=True)
            raise

        return self.db.get_document(doc_id).info

    def add_files(self, paths: list[Path], progress: ProgressFn | None = None) -> AddReport:
        added: list[DocumentInfo] = []
        skipped: list[str] = []
        errors: list[tuple[str, str]] = []
        total = len(paths)

        for done, supplied_path in enumerate(paths, start=1):
            path = Path(supplied_path)
            try:
                info = self._ingest(path)
            except _AlreadyImported:
                skipped.append(path.name)
                message = f"Pominięto duplikat: {path.name}"
            except sqlite3.IntegrityError as exc:
                if "UNIQUE constraint failed" in str(exc):
                    skipped.append(path.name)
                    message = f"Pominięto duplikat: {path.name}"
                else:
                    errors.append((path.name, str(exc)))
                    message = f"Błąd: {path.name}"
            except ExtractionError as exc:
                errors.append((path.name, str(exc)))
                message = f"Nie można dodać {path.name}: {exc}"
            except Exception as exc:  # noqa: BLE001
                errors.append((path.name, str(exc)))
                message = f"Błąd: {path.name}"
            else:
                added.append(info)
                message = f"Dodano: {path.name}"
                self._on_corpus_changed()
            finally:
                if progress is not None:
                    progress(done, total, message)

        return AddReport(added=added, skipped=skipped, errors=errors)

    def delete_document(self, doc_id: int) -> None:
        self.db.delete_document(doc_id)
        self._on_corpus_changed()

    def import_arxiv(self, query: str, max_results: int, progress: ProgressFn | None = None) -> AddReport:
        query = query.strip()
        if not query:
            return AddReport(added=[], skipped=[], errors=[("arXiv", "Podaj zapytanie do arXiv.")])

        max_results = max(1, min(100, int(max_results)))
        try:
            papers = self.arxiv.search(query, max_results)
        except Exception as exc:  # noqa: BLE001
            return AddReport(added=[], skipped=[], errors=[("arXiv", f"arXiv niedostępny: {exc}")])

        added: list[DocumentInfo] = []
        skipped: list[str] = []
        errors: list[tuple[str, str]] = []
        total = len(papers)

        with tempfile.TemporaryDirectory(prefix="edt_arxiv_") as temp_dir:
            for done, paper in enumerate(papers, start=1):
                identifier = paper.arxiv_id
                try:
                    if self.db.exists(arxiv_id=identifier):
                        raise _AlreadyImported(f"Artykuł {identifier} jest już w bazie")

                    path = self.arxiv.download(paper, Path(temp_dir))
                    info = self._ingest(
                        path,
                        meta_override={
                            "title": paper.title,
                            "authors": ", ".join(paper.authors),
                            "published": paper.published,
                            "arxiv_id": identifier,
                            "source": "arxiv",
                        },
                    )
                except _AlreadyImported:
                    skipped.append(identifier)
                    message = f"Pominięto duplikat: {identifier}"
                except sqlite3.IntegrityError as exc:
                    if "UNIQUE constraint failed" in str(exc):
                        skipped.append(identifier)
                        message = f"Pominięto duplikat: {identifier}"
                    else:
                        errors.append((identifier, str(exc)))
                        message = f"Błąd importu: {identifier}"
                except Exception as exc:  # noqa: BLE001
                    errors.append((identifier, str(exc)))
                    message = f"Błąd importu {identifier}: {exc}"
                else:
                    added.append(info)
                    message = f"Dodano z arXiv: {identifier}"
                    self._on_corpus_changed()
                finally:
                    if progress is not None:
                        progress(done, total, message)

        return AddReport(added=added, skipped=skipped, errors=errors)

    def search(
        self, query: str, method: SearchMethod, top_k: int = 10,
        entity_filter: EntityFilter | None = None, lemma_mode: bool = True,
    ) -> list[SearchHit]:
        if method not in (SearchMethod.KEYWORD, SearchMethod.TFIDF, SearchMethod.SEMANTIC):
            raise ValueError(f"Nieznana metoda wyszukiwania: {method}")
        if not query.strip() or top_k <= 0 or not has_content(query):
            return []

        doc_ids = (
            self.db.doc_ids_with_entity(entity_filter)
            if entity_filter is not None and not entity_filter.is_empty
            else None
        )
        if method == SearchMethod.KEYWORD:
            return self.keyword_searcher.search(query, lemma_mode=lemma_mode, doc_ids=doc_ids)[:top_k]

        if method == SearchMethod.TFIDF:
            query_lemmas = self.nlp.lemmatize_query(query)[1]
            if not query_lemmas:
                return []
            ranked = self.tfidf_searcher.search(query_lemmas, doc_ids=doc_ids)[:top_k]
        else:
            if doc_ids is not None and not doc_ids:
                return []
            self.ensure_embeddings()
            if self.semantic_searcher.matrix.shape[0] == 0:
                return []
            vectors = np.asarray(self.embedder.encode_queries([query]), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != 1:
                raise ValueError("Embedder zwrócił nieprawidłowy wektor zapytania")
            ranked = self.semantic_searcher.search(vectors[0], doc_ids=doc_ids)[:top_k]

        if not ranked:
            return []
        infos = {doc.id: doc for doc in self.db.list_documents()}
        chunks = {chunk.id: chunk.text for chunk in self.db.all_chunks()}
        return [
            SearchHit(
                doc_id=doc_id,
                title=infos[doc_id].title,
                score=score,
                snippet=(chunks.get(chunk_id, "")[:300].strip() if chunk_id is not None else ""),
                rank=index,
            )
            for index, (doc_id, score, chunk_id) in enumerate(ranked, start=1)
        ]

    def compare(
        self, query: str, top_k: int = 10, entity_filter: EntityFilter | None = None,
        lemma_mode: bool = True,
    ) -> ComparisonResult:
        hits = {
            SearchMethod.KEYWORD: self.search(
                query, SearchMethod.KEYWORD, top_k=top_k,
                entity_filter=entity_filter, lemma_mode=lemma_mode,
            ),
            SearchMethod.TFIDF: self.search(
                query, SearchMethod.TFIDF, top_k=top_k,
                entity_filter=entity_filter,
            ),
            SearchMethod.SEMANTIC: self.search(
                query, SearchMethod.SEMANTIC, top_k=top_k,
                entity_filter=entity_filter,
            ),
        }
        return compare_rankings(query=query, top_k=top_k, hits=hits)

    def entity_labels(self) -> list[str]:
        return sorted({entry.label for _, entry in self.db.entities()})

    def list_entities(
        self, label: str | None = None, text_query: str | None = None, limit: int = 500,
    ) -> list[EntitySummary]:
        if limit <= 0:
            return []
        query = (text_query or "").strip().lower()
        groups: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
        for doc_id, mention in self.db.entities():
            if label is not None and mention.label != label:
                continue
            if query and query not in mention.lemma_key.lower():
                continue
            groups[(mention.lemma_key, mention.label)].append((doc_id, mention.text))

        result: list[EntitySummary] = []
        for (key, kind), occurrences in groups.items():
            surface_counts = Counter(surface for _, surface in occurrences)
            display_text = min(
                surface_counts,
                key=lambda surface: (-surface_counts[surface], surface.casefold(), surface),
            )
            result.append(EntitySummary(
                lemma_key=key,
                label=kind,
                display_text=display_text,
                n_mentions=len(occurrences),
                n_docs=len({doc_id for doc_id, _ in occurrences}),
            ))
        result.sort(key=lambda e: (-e.n_mentions, e.lemma_key, e.label))
        return result[:limit]

    def documents_with_entity(self, lemma_key: str, label: str) -> list[EntityOccurrence]:
        by_doc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, mention in self.db.entities():
            if mention.lemma_key == lemma_key and mention.label == label:
                by_doc[doc_id].append((mention.start, mention.end))

        result: list[EntityOccurrence] = []
        for doc_id, ranges in by_doc.items():
            document = self.db.get_document(doc_id)
            text = document.text
            snippets = [
                text[max(0, start - 80):min(len(text), end + 80)]
                for start, end in sorted(ranges)[:3]
            ]
            result.append(EntityOccurrence(
                doc_id=doc_id,
                title=document.info.title,
                n_mentions=len(ranges),
                snippets=snippets,
            ))
        result.sort(key=lambda item: (-item.n_mentions, item.title.casefold(), item.doc_id))
        return result

    def top_entities(self, labels: list[str], n: int = 10) -> dict[str, list[EntitySummary]]:
        return {label: self.list_entities(label=label, limit=n) for label in labels}

    def compare_ner(self, doc_id: int) -> NerComparison:
        document = self.db.get_document(doc_id)
        predictions = self.hf_ner.predict(document.text)
        return compare_ner_mentions(document.entities, predictions, doc_id)

    def stats(self) -> CorpusStats:
        docs = self.db.list_documents()
        label_counts = dict(Counter(mention.label for _, mention in self.db.entities()))
        return compute_stats(
            docs=docs,
            top_terms=self.tfidf_searcher.top_terms(20),
            label_counts=label_counts,
        )
