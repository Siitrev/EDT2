"""Fasada aplikacji: jedyny punkt wejścia GUI do logiki.

`AppService` to kontrakt. `FakeService` (edt.fake_service) implementuje go na danych
przykładowych, `RealService` (dodawany w kolejnych zadaniach) na prawdziwej bazie.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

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
