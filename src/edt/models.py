"""Kontrakt danych między warstwą `core` a GUI.

Wszystkie struktury są niezmienne (frozen). GUI zna tylko te typy i `AppService`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable


class SearchMethod(StrEnum):
    KEYWORD = "keyword"
    TFIDF = "tfidf"
    SEMANTIC = "semantic"


METHOD_LABELS: dict[SearchMethod, str] = {
    SearchMethod.KEYWORD: "Słowa kluczowe",
    SearchMethod.TFIDF: "TF-IDF",
    SearchMethod.SEMANTIC: "Semantyczne",
}

# Kolejność par w ComparisonResult.overlap / jaccard.
METHOD_PAIRS: list[tuple[SearchMethod, SearchMethod]] = [
    (SearchMethod.KEYWORD, SearchMethod.TFIDF),
    (SearchMethod.KEYWORD, SearchMethod.SEMANTIC),
    (SearchMethod.TFIDF, SearchMethod.SEMANTIC),
]

ProgressFn = Callable[[int, int, str], None]
"""(wykonane, wszystkie, komunikat)"""


@dataclass(frozen=True)
class DocumentInfo:
    id: int
    title: str
    source: str  # "upload" | "arxiv"
    file_type: str  # "pdf" | "txt"
    authors: str
    published: str | None
    arxiv_id: str | None
    n_words: int
    n_pages: int | None
    n_entities: int
    added_at: str


@dataclass(frozen=True)
class EntityMention:
    text: str
    label: str
    lemma_key: str
    start: int
    end: int
    model: str = "spacy"


@dataclass(frozen=True)
class Document:
    info: DocumentInfo
    text: str
    entities: list[EntityMention]


@dataclass(frozen=True)
class EntityFilter:
    lemma_key: str | None = None
    label: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.lemma_key and not self.label


@dataclass(frozen=True)
class SearchHit:
    doc_id: int
    title: str
    score: float
    snippet: str
    rank: int  # od 1


@dataclass(frozen=True)
class ComparisonRow:
    doc_id: int
    title: str
    ranks: dict[SearchMethod, int | None]


@dataclass(frozen=True)
class ComparisonResult:
    query: str
    top_k: int
    hits: dict[SearchMethod, list[SearchHit]]
    rows: list[ComparisonRow]
    overlap: dict[tuple[SearchMethod, SearchMethod], int]
    jaccard: dict[tuple[SearchMethod, SearchMethod], float]


@dataclass(frozen=True)
class EntitySummary:
    lemma_key: str
    label: str
    display_text: str
    n_mentions: int
    n_docs: int


@dataclass(frozen=True)
class EntityOccurrence:
    doc_id: int
    title: str
    n_mentions: int
    snippets: list[str]  # max 3, ±80 znaków


@dataclass(frozen=True)
class NerComparison:
    doc_id: int
    spacy_counts: dict[str, int]
    hf_counts: dict[str, int]
    agreed: int
    only_spacy: list[str]
    only_hf: list[str]


@dataclass(frozen=True)
class CorpusStats:
    n_docs: int
    n_words_total: int
    words_min: int
    words_max: int
    words_mean: float
    doc_lengths: list[int]
    top_terms: list[tuple[str, int]]
    label_counts: dict[str, int]
    source_counts: dict[str, int]


@dataclass(frozen=True)
class AddReport:
    added: list[DocumentInfo]
    skipped: list[str]
    errors: list[tuple[str, str]]  # (nazwa, komunikat)
