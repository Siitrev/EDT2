from __future__ import annotations

from collections import Counter

from edt.models import CorpusStats, DocumentInfo


def compute_stats(
    docs: list[DocumentInfo],
    top_terms: list[tuple[str, int]],
    label_counts: dict[str, int],
) -> CorpusStats:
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
