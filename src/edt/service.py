"""Kontrakt warstwy aplikacji i serwis pracujący na prawdziwej bazie SQLite.

GUI komunikuje się wyłącznie przez AppService; ten moduł nie importuje Tkinter.
Taski 7–8 obsługują dokumenty i import z arXiv. Task 9 dodaje
wyszukiwanie po słowach kluczowych, a Task 10 indeks TF-IDF.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Protocol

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
from edt.search.keyword import KeywordSearcher
from edt.search.tfidf import TfidfSearcher
from edt.storage.db import ChunkRow, Database, NewDocumentRow


class AppService(Protocol):
    # --- baza dokumentów ---
    def list_documents(self) -> list[DocumentInfo]: ...

    def get_document(self, doc_id: int) -> Document: ...

    def add_files(self, paths: list[Path], progress: ProgressFn | None = None) -> AddReport: ...

    def import_arxiv(self, query: str, max_results: int, progress: ProgressFn | None = None) -> AddReport: ...

    def delete_document(self, doc_id: int) -> None: ...

    # --- wyszukiwanie ---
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

    # --- encje ---
    def entity_labels(self) -> list[str]: ...

    def list_entities(
        self, label: str | None = None, text_query: str | None = None, limit: int = 500
    ) -> list[EntitySummary]: ...

    def documents_with_entity(self, lemma_key: str, label: str) -> list[EntityOccurrence]: ...

    def top_entities(self, labels: list[str], n: int = 10) -> dict[str, list[EntitySummary]]: ...

    def compare_ner(self, doc_id: int) -> NerComparison: ...

    # --- statystyki ---
    def stats(self) -> CorpusStats: ...


class _AlreadyImported(Exception):
    """Sygnalizuje duplikat, aby dodać go do AddReport.skipped, nie errors."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RealService:
    """Dokumenty są trwałe w SQLite, a oryginały w settings.files_dir.

    Analiza spaCy jest wykonywana tylko dla nowych, poprawnych dokumentów.
    Operacje z GUI uruchamiane są na wątku BackgroundRunner.
    """

    def __init__(
        self, settings: Settings, nlp: NlpPipeline | None = None,
        arxiv: ArxivClient | None = None,
    ) -> None:
        self.settings = settings
        self.settings.files_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.db_path, files_dir=settings.files_dir)
        self.nlp = nlp if nlp is not None else NlpPipeline(settings.spacy_model)
        self.arxiv = arxiv if arxiv is not None else ArxivClient()
        self.keyword_searcher = KeywordSearcher(self.db, self.nlp)
        self.tfidf_searcher = TfidfSearcher()
        # Baza mogła zawierać dokumenty już przed ponownym uruchomieniem GUI.
        self._on_corpus_changed()

    def initialize_models(self) -> None:
        """Wczytaj model spaCy; GUI wywołuje to w pojedynczym wątku roboczym."""
        _ = self.nlp.nlp

    def close(self) -> None:
        self.db.close()

    def list_documents(self) -> list[DocumentInfo]:
        return self.db.list_documents()

    def get_document(self, doc_id: int) -> Document:
        return self.db.get_document(doc_id)

    def _on_corpus_changed(self) -> None:
        """Rebuild TF-IDF from SQLite whenever documents change (Task 10).

        Task 11 will also refresh the semantic index here.
        """
        docs = self.db.all_docs_lemmas("filtered")
        chunks = [
            (chunk.id, chunk.doc_id, chunk.lemmas_filtered)
            for chunk in self.db.all_chunks()
            if chunk.id is not None and chunk.doc_id is not None
        ]
        self.tfidf_searcher.fit(docs, chunks)

    def _copy_path(self, source: Path, sha256: str) -> Path:
        """Nie nadpisuj istniejących plików przy kolizji skrótu nazwy."""
        name = source.name
        for width in (8, 12, 16, 32, 64):
            target = self.settings.files_dir / f"{sha256[:width]}_{name}"
            if not target.exists():
                return target
            if target.is_file() and _sha256(target) == sha256:
                # Stara kopia tego samego pliku, np. po przerwanym dodawaniu.
                return target
        raise OSError(f"Nie można znaleźć bezpiecznej nazwy kopii dla {name}")

    def _ingest(self, path: Path, meta_override: dict | None = None) -> DocumentInfo:
        """Wspólny import pliku/arXiv.

        Najpierw walidacja i analiza, następnie kopia oryginału i jedna
        transakcja SQLite. Nie zostawiamy pliku przy błędnej ekstrakcji.
        """
        path = Path(path)
        meta = meta_override or {}
        digest = _sha256(path)
        if self.db.exists(sha256=digest, arxiv_id=meta.get("arxiv_id")):
            raise _AlreadyImported(f"Dokument już istnieje: {path.name}")

        raw = extract(path, strip_references=self.settings.strip_references)
        # extract() już wykonuje clean_text — ponowne czyszczenie zmieniałoby
        # offsety znaków i niepotrzebnie przetwarzało tekst drugi raz.
        text = raw.text
        chunks = make_chunks(text, words=self.settings.chunk_words, stride=self.settings.chunk_stride)
        analysis = self.nlp.analyze(text, chunks)
        if len(analysis.chunk_lemmas) != len(chunks):
            raise ValueError("NLP zwróciło nieprawidłową liczbę fragmentów")

        prepared_chunks = [
            ChunkRow(
                idx=chunk.idx,
                start_char=chunk.start,
                end_char=chunk.end,
                text=chunk.text,
                lemmas_all=analysis.chunk_lemmas[i][0],
                lemmas_filtered=analysis.chunk_lemmas[i][1],
            )
            for i, chunk in enumerate(chunks)
        ]
        destination = self._copy_path(path, digest)
        made_copy = not destination.exists()
        if made_copy:
            try:
                shutil.copy2(path, destination)
            except Exception:
                # copy2 może pozostawić niedokończony plik przy braku miejsca.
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
                # Duplikat pojawiający się między sprawdzeniem a INSERT.
                if "UNIQUE constraint failed" in str(exc):
                    skipped.append(path.name)
                    message = f"Pominięto duplikat: {path.name}"
                else:
                    errors.append((path.name, str(exc)))
                    message = f"Błąd: {path.name}"
            except ExtractionError as exc:
                errors.append((path.name, str(exc)))
                message = f"Nie można dodać {path.name}: {exc}"
            except Exception as exc:  # noqa: BLE001 - błędy są raportowane per plik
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
        """Pobiera artykuły po kolei; awaria pojedynczego PDF nie przerywa partii.

        Zapisy są trwałe po każdym artykule. Pliki pobrane do katalogu
        tymczasowego znikają po przetworzeniu, a w ``data/files`` pozostają
        tylko oryginały dokumentów poprawnie zapisanych w SQLite.
        """
        query = query.strip()
        if not query:
            return AddReport(added=[], skipped=[], errors=[("arXiv", "Podaj zapytanie do arXiv.")])

        max_results = max(1, min(100, int(max_results)))
        try:
            papers = self.arxiv.search(query, max_results)
        except Exception as exc:  # noqa: BLE001 - błędy API trafiają do raportu GUI
            return AddReport(added=[], skipped=[], errors=[("arXiv", f"arXiv niedostępny: {exc}")])

        added: list[DocumentInfo] = []
        skipped: list[str] = []
        errors: list[tuple[str, str]] = []
        total = len(papers)

        with tempfile.TemporaryDirectory(prefix="edt_arxiv_") as temp_dir:
            for done, paper in enumerate(papers, start=1):
                identifier = paper.arxiv_id
                try:
                    # Duplikat po arxiv_id sprawdzamy PRZED pobraniem PDF.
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
                except Exception as exc:  # noqa: BLE001 - kolejne pliki muszą się dodać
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
        """Search with keyword matching or cosine similarity (TF-IDF).

        Entity filtering restricts candidates consistently for both methods.
        Semantic search is introduced in Task 11.
        """
        if method == SearchMethod.SEMANTIC:
            raise NotImplementedError("Wyszukiwanie semantyczne pojawi się w zadaniu 11.")
        if method not in (SearchMethod.KEYWORD, SearchMethod.TFIDF):
            raise ValueError(f"Nieznana metoda wyszukiwania: {method}")
        if not query.strip() or top_k <= 0:
            return []

        doc_ids = (
            self.db.doc_ids_with_entity(entity_filter)
            if entity_filter is not None and not entity_filter.is_empty
            else None
        )
        if method == SearchMethod.KEYWORD:
            return self.keyword_searcher.search(query, lemma_mode=lemma_mode, doc_ids=doc_ids)[:top_k]

        # Query lemmas are filtered by the same spaCy rules as the indexed docs.
        query_lemmas = self.nlp.lemmatize_query(query)[1]
        if not query_lemmas:
            return []
        ranked = self.tfidf_searcher.search(query_lemmas, doc_ids=doc_ids)[:top_k]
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
        raise NotImplementedError("Porównanie rankingów będzie dostępne od zadania 12.")

    def entity_labels(self) -> list[str]:
        return sorted({entry.label for _, entry in self.db.entities()})

    def list_entities(
        self, label: str | None = None, text_query: str | None = None, limit: int = 500,
    ) -> list[EntitySummary]:
        # Task 13: agregacja i filtrowanie encji.
        return []

    def documents_with_entity(self, lemma_key: str, label: str) -> list[EntityOccurrence]:
        return []

    def top_entities(self, labels: list[str], n: int = 10) -> dict[str, list[EntitySummary]]:
        return {label: [] for label in labels}

    def compare_ner(self, doc_id: int) -> NerComparison:
        raise NotImplementedError("Porównanie spaCy z HuggingFace NER będzie dostępne od zadania 13.")

    def stats(self) -> CorpusStats:
        """Rzeczywiste podstawowe liczby, bez top-termów (zostaną dodane w T14)."""
        docs = self.db.list_documents()
        lengths = [doc.n_words for doc in docs]
        source_counts = dict(Counter(doc.source for doc in docs))
        label_counts = dict(Counter(entry.label for _, entry in self.db.entities()))
        return CorpusStats(
            n_docs=len(docs),
            n_words_total=sum(lengths),
            words_min=min(lengths, default=0),
            words_max=max(lengths, default=0),
            words_mean=sum(lengths) / len(lengths) if lengths else 0.0,
            doc_lengths=lengths,
            top_terms=[],
            label_counts=label_counts,
            source_counts=source_counts,
        )
