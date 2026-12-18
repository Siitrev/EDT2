"""Podstawowe statystyki anglojęzycznego korpusu dokumentów.

Funkcja nie czyta bazy ani nie zależy od GUI.  Dane słów kluczowych
pochodzą z bieżącego indeksu TF-IDF (surowa liczność lematów).
"""

from __future__ import annotations

from collections import Counter

from edt.models import CorpusStats, DocumentInfo


def compute_stats(
    docs: list[DocumentInfo],
    top_terms: list[tuple[str, int]],
    label_counts: dict[str, int],
) -> CorpusStats:
    """Zwróć statystyki dokumentów, bez modyfikowania danych wejściowych.

    ``top_terms`` to 20 najczęstszych lematów bez stopwords, policzonych
    przez ``TfidfSearcher.top_terms``. ``label_counts`` to wystąpienia
    encji spaCy (nie liczba różnych encji ani dokumentów z encją).
    """
    if not docs:
        return CorpusStats(
            n_docs=0,
            n_words_total=0,
            words_min=0,
            words_max=0,
            words_mean=0.0,
            doc_lengths=[],
            top_terms=[],
            label_counts={},
            source_counts={},
        )

    lengths = [doc.n_words for doc in docs]
    total = sum(lengths)
    return CorpusStats(
        n_docs=len(docs),
        n_words_total=total,
        words_min=min(lengths),
        words_max=max(lengths),
        words_mean=total / len(lengths),
        doc_lengths=lengths,
        top_terms=list(top_terms),
        label_counts=dict(label_counts),
        source_counts=dict(Counter(doc.source for doc in docs)),
    )
