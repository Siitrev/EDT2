"""Wyszukiwanie po słowach kluczowych bez modeli generatywnych.

Tryb dokładny używa wyrażeń regularnych w tekście źródłowym, a tryb
lematów porównuje słowa zapytania z polem ``lemmas_all`` w SQLite.
Interfejs i ranking są zgodne z kontraktem ``SearchHit`` GUI.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Pattern

from edt.models import SearchHit
from edt.nlp.pipeline import NlpPipeline
from edt.search.query import parse_query
from edt.storage.db import ChunkRow, Database


def _pattern(words: list[str], lemma_mode: bool) -> Pattern[str]:
    # W lematach słowa są rozdzielone pojedynczymi spacjami; w tekście
    # oryginalnym dopuszczamy również wiele białych znaków.
    expression = r"\s+".join(re.escape(word) for word in words)
    if lemma_mode:
        return re.compile(r"(?<!\S)" + expression + r"(?!\S)")
    return re.compile(r"\b" + expression + r"\b", re.IGNORECASE)


def _clip(text: str, center_start: int, center_end: int, radius: int = 150) -> str:
    start = max(0, center_start - radius)
    end = min(len(text), center_end + radius)
    snippet = text[start:end].strip()
    return ("…" if start else "") + snippet + ("…" if end < len(text) else "")


def _chunk_snippet(
    chunks: list[ChunkRow],
    matched_groups: list[list[Pattern[str]]],
) -> str:
    """Wybiera fragment o największej liczbie trafień zapytania."""
    if not chunks:
        return ""

    def score(chunk: ChunkRow) -> int:
        return sum(
            len(list(pattern.finditer(chunk.lemmas_all)))
            for group in matched_groups
            for pattern in group
        )

    best = max(chunks, key=score)  # zachowuje kolejność przy remisie
    snippet = best.text[:300].strip()
    return snippet + ("…" if len(best.text) > 300 else "")


class KeywordSearcher:
    """Prosty ranking: liczba wystąpień termów w pasujących grupach OR.

    Wyniki sortowane są malejąco po wyniku, potem rosnąco po identyfikatorze.
    Wyszukiwarka nie przechowuje indeksu w pamięci, więc natychmiast widzi
    dokumenty dodane/usunięte z SQLite.
    """

    def __init__(self, db: Database, nlp: NlpPipeline):
        self.db = db
        self.nlp = nlp

    def search(
        self,
        q: str,
        lemma_mode: bool,
        doc_ids: set[int] | None = None,
    ) -> list[SearchHit]:
        parsed = parse_query(q)
        if not parsed.groups or (doc_ids is not None and not doc_ids):
            return []

        patterns: list[list[Pattern[str]]] = []
        for group in parsed.groups:
            compiled: list[Pattern[str]] = []
            for term in group:
                words = self.nlp.lemmatize_query(" ".join(term))[0] if lemma_mode else term
                if words:
                    compiled.append(_pattern(words, lemma_mode))
                else:
                    # Brak lematów (np. sama interpunkcja) nie może uczynić
                    # zapytania bardziej ogólnym; taki termin jest niewykonalny.
                    compiled = []
                    break
            if compiled:
                patterns.append(compiled)
        if not patterns:
            return []

        lemmas_by_doc = dict(self.db.all_docs_lemmas("all")) if lemma_mode else {}
        chunks_by_doc: dict[int, list[ChunkRow]] = defaultdict(list)
        if lemma_mode:
            for chunk in self.db.all_chunks():
                if doc_ids is None or chunk.doc_id in doc_ids:
                    chunks_by_doc[chunk.doc_id].append(chunk)

        hits: list[SearchHit] = []
        for info in self.db.list_documents():
            if doc_ids is not None and info.id not in doc_ids:
                continue
            document_text = self.db.get_document(info.id).text
            searchable = lemmas_by_doc.get(info.id, "") if lemma_mode else document_text
            if not searchable:
                continue

            total = 0
            matched_groups: list[list[Pattern[str]]] = []
            earliest: tuple[int, int] | None = None
            for group in patterns:
                matches = [list(pattern.finditer(searchable)) for pattern in group]
                if not all(matches):
                    continue
                matched_groups.append(group)
                total += sum(len(occurrences) for occurrences in matches)
                for occurrences in matches:
                    first = occurrences[0]
                    if earliest is None or first.start() < earliest[0]:
                        earliest = (first.start(), first.end())

            if total == 0:
                continue
            if lemma_mode:
                snippet = _chunk_snippet(chunks_by_doc.get(info.id, []), matched_groups)
                if not snippet:
                    snippet = document_text[:300].strip()
            else:
                assert earliest is not None
                snippet = _clip(document_text, *earliest)

            hits.append(SearchHit(doc_id=info.id, title=info.title, score=float(total), snippet=snippet, rank=0))

        hits.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return [
            SearchHit(doc_id=hit.doc_id, title=hit.title, score=hit.score, snippet=hit.snippet, rank=rank)
            for rank, hit in enumerate(hits, start=1)
        ]
