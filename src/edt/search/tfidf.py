"""TF-IDF ranking of English-language documents and their best text chunks.

The input is already lemmatized and stopword-filtered by ``NlpPipeline``.
The index is in memory; the source of truth remains SQLite.
"""

from __future__ import annotations

from collections import Counter
from threading import RLock

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TfidfSearcher:
    """Cosine-similarity search over documents with chunk-level snippets.

    ``fit`` may be called repeatedly, including with an empty corpus.  The
    vectorizer is fitted on DOCUMENTS only; chunks use the same vocabulary and
    IDF, ensuring their scores are comparable within a document.  Scikit-learn
    L2-normalizes each TF-IDF row by default.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._reset()

    def _reset(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_ids: list[int] = []
        self._doc_matrix: csr_matrix | None = None
        self._chunk_ids: list[int] = []
        self._chunk_doc_ids: list[int] = []
        self._chunk_matrix: csr_matrix | None = None
        self._term_counts: Counter[str] = Counter()

    def fit(
        self,
        docs: list[tuple[int, str]],
        chunks: list[tuple[int, int, str]],
    ) -> None:
        """Rebuild the index from ``(doc_id, lemmas_filtered)`` entries.

        ``chunks`` contains ``(chunk_id, doc_id, lemmas_filtered)``.
        An empty corpus or corpus containing only stopwords is valid.
        """
        with self._lock:
            self._reset()
            if not docs:
                return

            doc_ids = [doc_id for doc_id, _ in docs]
            texts = [lemmas.strip() for _, lemmas in docs]
            if not any(texts):
                return

            vectorizer = TfidfVectorizer(
                token_pattern=r"\S+",
                lowercase=False,
                sublinear_tf=True,
                min_df=1,
            )
            doc_matrix = vectorizer.fit_transform(texts).tocsr()
            # Use the exact same vocabulary for *raw* counts, not TF-IDF weights.
            counts = CountVectorizer(
                token_pattern=r"\S+",
                lowercase=False,
                vocabulary=vectorizer.vocabulary_,
            ).transform(texts)
            frequencies = np.asarray(counts.sum(axis=0)).ravel()
            term_counts = Counter({
                word: int(frequencies[index])
                for word, index in vectorizer.vocabulary_.items()
                if frequencies[index] > 0
            })

            # Ignore orphan chunks; they must never produce snippets for a
            # document that is not part of this index.
            valid = set(doc_ids)
            actual_chunks = [row for row in chunks if row[1] in valid]
            chunk_matrix = (
                vectorizer.transform([lemmas for _, _, lemmas in actual_chunks]).tocsr()
                if actual_chunks else None
            )

            # Publish the fully-built index only after all computations succeed.
            self._vectorizer = vectorizer
            self._doc_ids = doc_ids
            self._doc_matrix = doc_matrix
            self._chunk_ids = [chunk_id for chunk_id, _, _ in actual_chunks]
            self._chunk_doc_ids = [doc_id for _, doc_id, _ in actual_chunks]
            self._chunk_matrix = chunk_matrix
            self._term_counts = term_counts

    def search(
        self,
        query_lemmas: list[str],
        doc_ids: set[int] | None = None,
    ) -> list[tuple[int, float, int | None]]:
        """Return ``(doc_id, cosine_score, best_chunk_id)`` sorted by score.

        Excludes nonmatching documents, nonfinite/zero scores and documents
        outside the optional entity-filtered set.  A score tie is resolved by
        document id (and a chunk tie by its input order).
        """
        if not query_lemmas or (doc_ids is not None and not doc_ids):
            return []
        with self._lock:
            if self._vectorizer is None or self._doc_matrix is None:
                return []

            query = self._vectorizer.transform([" ".join(query_lemmas)])
            if query.nnz == 0:
                return []

            scores = np.asarray((self._doc_matrix @ query.T).toarray()).ravel()
            matches = [
                (doc_id, float(score))
                for doc_id, score in zip(self._doc_ids, scores)
                if (doc_ids is None or doc_id in doc_ids)
                and np.isfinite(score) and score > 0.0
            ]
            if not matches:
                return []

            best_chunk: dict[int, tuple[int, float]] = {}
            if self._chunk_matrix is not None:
                chunk_scores = np.asarray((self._chunk_matrix @ query.T).toarray()).ravel()
                eligible_ids = {doc_id for doc_id, _ in matches}
                for index, (chunk_doc_id, score) in enumerate(zip(self._chunk_doc_ids, chunk_scores)):
                    if chunk_doc_id not in eligible_ids or not np.isfinite(score):
                        continue
                    previous = best_chunk.get(chunk_doc_id)
                    if previous is None or score > previous[1]:
                        best_chunk[chunk_doc_id] = (self._chunk_ids[index], float(score))

            matches.sort(key=lambda result: (-result[1], result[0]))
            return [
                (doc_id, score, best_chunk[doc_id][0] if doc_id in best_chunk else None)
                for doc_id, score in matches
            ]

    def top_terms(self, n: int) -> list[tuple[str, int]]:
        """Most common lemmas (raw counts, descending), alphabetic tie break."""
        if n <= 0:
            return []
        with self._lock:
            return sorted(self._term_counts.items(), key=lambda item: (-item[1], item[0]))[:n]
