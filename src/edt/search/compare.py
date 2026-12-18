"""Porównywanie pozycji dokumentów w rankingach trzech metod wyszukiwania.

Nie zależy od SQLite, modeli NLP ani GUI. Zwraca struktury z models.py,
które może bezpośrednio wyświetlać zakładka porównania w Tkinterze.
"""

from __future__ import annotations

from edt.models import (
    METHOD_PAIRS,
    ComparisonResult,
    ComparisonRow,
    SearchHit,
    SearchMethod,
)


def compare_rankings(
    query: str,
    top_k: int,
    hits: dict[SearchMethod, list[SearchHit]],
) -> ComparisonResult:
    """Oblicza sumę wyników, nakładanie i podobieństwo list top-k.

    Każda metoda ma własny ranking (pozycje zaczynają się od 1).
    Wiersze tabeli zawierają sumę unikalnych dokumentów ze wszystkich list.
    Brak dokumentu w danej liście oznacza ``None`` dla jego pozycji.

    Kolejność wierszy: najlepsza pozycja w dowolnej metodzie,
    alfabetyczny tytuł (bez rozróżniania wielkości liter), doc_id.
    Funkcja nie modyfikuje przekazanych list ani obiektów SearchHit.
    """
    limit = max(0, top_k)
    bounded: dict[SearchMethod, list[SearchHit]] = {}
    ranks_by_doc: dict[int, dict[SearchMethod, int | None]] = {}
    titles: dict[int, str] = {}

    for method in SearchMethod:
        # Serwis zwraca już rankingi w kolejności pozycji. Sortujemy również
        # wejście do funkcji pomocniczej, jeśli wywołujący przekazał inną
        # kolejność. Duplikat doc_id w ramach metody liczy się tylko raz.
        selected: list[SearchHit] = []
        seen: set[int] = set()
        for hit in sorted(hits.get(method, []), key=lambda h: h.rank):
            if hit.doc_id in seen:
                continue
            if len(selected) >= limit:
                break
            seen.add(hit.doc_id)
            selected.append(hit)
            titles.setdefault(hit.doc_id, hit.title)
            ranks_by_doc.setdefault(hit.doc_id, {})[method] = hit.rank
        bounded[method] = selected

    rows = [
        ComparisonRow(
            doc_id=doc_id,
            title=titles[doc_id],
            ranks={method: ranks.get(method) for method in SearchMethod},
        )
        for doc_id, ranks in ranks_by_doc.items()
    ]
    rows.sort(key=lambda row: (
        min(rank for rank in row.ranks.values() if rank is not None),
        row.title.casefold(),
        row.doc_id,
    ))

    sets = {method: {hit.doc_id for hit in bounded[method]} for method in SearchMethod}
    overlap: dict[tuple[SearchMethod, SearchMethod], int] = {}
    jaccard: dict[tuple[SearchMethod, SearchMethod], float] = {}
    for first, second in METHOD_PAIRS:
        intersection = len(sets[first] & sets[second])
        union = len(sets[first] | sets[second])
        overlap[first, second] = intersection
        jaccard[first, second] = intersection / union if union else 0.0

    return ComparisonResult(
        query=query,
        top_k=top_k,
        hits=bounded,
        rows=rows,
        overlap=overlap,
        jaccard=jaccard,
    )
