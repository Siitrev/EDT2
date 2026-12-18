"""Wyszukiwanie semantyczne w embeddingach fragmentów dokumentów.

Model E5 używa osobnych prefiksów dla zapytań i tekstów dokumentów.
Wszystkie wektory są przechowywane jako float32 i normalizowane L2,
dzięki czemu iloczyn skalarny odpowiada podobieństwu kosinusowemu.
"""

from __future__ import annotations

from threading import RLock
from typing import Protocol

import numpy as np

try:
    # W rzeczywistym środowisku jest zainstalowana zgodnie z pyproject.toml.
    # Import opcjonalny pozwala uruchomić testy FakeEmbedder bez pobierania HF.
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - środowisko testowe może nie mieć biblioteki
    SentenceTransformer = None  # type: ignore[assignment,misc]


class Embedder(Protocol):
    """Dwie ścieżki E5: zapytania i pasaże, wynik float32 [n, dim], L2."""

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


class E5Embedder:
    """Leniwie ładuje SentenceTransformer przy pierwszym kodowaniu.

    Nie wymusza obecności GPU. Jeśli CUDA jest dostępna, domyślnie używa GPU,
    w przeciwnym razie CPU. Nie pobiera modelu podczas tworzenia RealService.
    """

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._model = None
        self._lock = RLock()

    def _get_model(self):
        if self._model is None:
            if SentenceTransformer is None:
                raise ImportError("Brak sentence-transformers. Uruchom uv sync.")
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        with self._lock:
            model = self._get_model()
            batch_size = 32
            inputs = [prefix + text for text in texts]
            while True:
                try:
                    matrix = model.encode(
                        inputs,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    break
                except RuntimeError as exc:
                    # Na mobilnej GTX 1650 (4 GB) batch=32 może nie zmieścić
                    # się w VRAM. Najpierw próbujemy mniejsze partie na CUDA,
                    # dopiero potem przenosimy model na CPU.
                    if self.device != "cuda" or "out of memory" not in str(exc).lower():
                        raise
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if batch_size > 1:
                        batch_size = max(1, batch_size // 2)
                    else:
                        model.to("cpu")
                        self.device = "cpu"
        result = np.asarray(matrix, dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != len(texts):
            raise ValueError("Niepoprawny wymiar embeddingów zwróconych przez model E5")
        return result

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query: ")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")


class SemanticSearcher:
    """Indeks: jeden wiersz na fragment; score dokumentu = max score chunków."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.load(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 0), dtype=np.float32),
            [],
        )

    def load(
        self,
        chunk_ids: np.ndarray,
        doc_ids: np.ndarray,
        matrix: np.ndarray,
        texts: list[str],
    ) -> None:
        chunk_ids = np.asarray(chunk_ids, dtype=np.int64).reshape(-1)
        doc_ids = np.asarray(doc_ids, dtype=np.int64).reshape(-1)
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Macierz embeddingów musi mieć dwa wymiary")
        if not (len(chunk_ids) == len(doc_ids) == matrix.shape[0] == len(texts)):
            raise ValueError("Niezgodne rozmiary indeksu semantycznego")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Embeddingi zawierają NaN lub inf")

        # Umożliwia także bezpieczny odczyt embeddingów z bazy utworzonych
        # wcześniej. Zerowe wektory nie generują dzielenia przez zero.
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        with self._lock:
            self.chunk_ids = chunk_ids.copy()
            self.doc_ids = doc_ids.copy()
            self.matrix = np.ascontiguousarray(matrix)
            self.texts = list(texts)

    def search(self, query_vec: np.ndarray, doc_ids: set[int] | None = None) -> list[tuple[int, float, int]]:
        """Zwraca (doc_id, cosine_score, best_chunk_id), posortowane malejąco."""
        with self._lock:
            if not len(self.chunk_ids) or (doc_ids is not None and not doc_ids):
                return []
            vec = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            if vec.size != self.matrix.shape[1] or not np.all(np.isfinite(vec)):
                return []
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm <= 0:
                return []
            scores = self.matrix @ (vec / norm)
            best: dict[int, tuple[float, int]] = {}
            for i, score in enumerate(scores):
                doc_id = int(self.doc_ids[i])
                if (doc_ids is not None and doc_id not in doc_ids) or not np.isfinite(score):
                    continue
                chunk_id = int(self.chunk_ids[i])
                previous = best.get(doc_id)
                if previous is None or float(score) > previous[0] or (
                    float(score) == previous[0] and chunk_id < previous[1]
                ):
                    best[doc_id] = (float(score), chunk_id)
            return sorted(
                ((doc_id, score, chunk_id) for doc_id, (score, chunk_id) in best.items()),
                key=lambda entry: (-entry[1], entry[0]),
            )
