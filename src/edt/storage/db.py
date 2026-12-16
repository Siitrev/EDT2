"""SQLite: dokumenty, fragmenty (z embeddingami) i encje.

Jedno połączenie współdzielone przez wątki (`check_same_thread=False`), każda
operacja pod blokadą. Usunięcie dokumentu kaskadowo usuwa fragmenty i encje.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from edt.models import Document, DocumentInfo, EntityFilter, EntityMention

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    file_type TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '',
    published TEXT,
    arxiv_id TEXT UNIQUE,
    file_path TEXT,
    sha256 TEXT UNIQUE,
    n_words INTEGER NOT NULL,
    n_pages INTEGER,
    added_at TEXT NOT NULL,
    text TEXT NOT NULL,
    lemmas_all TEXT NOT NULL DEFAULT '',
    lemmas_filtered TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text TEXT NOT NULL,
    lemmas_all TEXT NOT NULL DEFAULT '',
    lemmas_filtered TEXT NOT NULL DEFAULT '',
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    label TEXT NOT NULL,
    lemma_key TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    model TEXT NOT NULL DEFAULT 'spacy'
);
CREATE INDEX IF NOT EXISTS ix_entities_key_label ON entities(lemma_key, label);
CREATE INDEX IF NOT EXISTS ix_entities_doc ON entities(doc_id);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
"""

_INFO_SQL = """
SELECT d.id, d.title, d.source, d.file_type, d.authors, d.published, d.arxiv_id,
       d.n_words, d.n_pages,
       (SELECT COUNT(*) FROM entities e WHERE e.doc_id = d.id AND e.model = 'spacy') AS n_entities,
       d.added_at
FROM documents d
"""


@dataclass(frozen=True)
class NewDocumentRow:
    title: str
    source: str
    file_type: str
    authors: str
    published: str | None
    arxiv_id: str | None
    file_path: str | None
    sha256: str | None
    n_words: int
    n_pages: int | None
    text: str
    lemmas_all: str
    lemmas_filtered: str


@dataclass(frozen=True)
class ChunkRow:
    idx: int
    start_char: int
    end_char: int
    text: str
    lemmas_all: str
    lemmas_filtered: str
    id: int | None = None
    doc_id: int | None = None
    embedding: np.ndarray | None = None


def _info(row: sqlite3.Row) -> DocumentInfo:
    return DocumentInfo(**{k: row[k] for k in row.keys()})


def _mention(row: sqlite3.Row) -> EntityMention:
    return EntityMention(row["text"], row["label"], row["lemma_key"], row["start_char"], row["end_char"], row["model"])


class Database:
    def __init__(self, path: Path, files_dir: Path | None = None) -> None:
        self.path = Path(path)
        self.files_dir = Path(files_dir).resolve() if files_dir else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- zapis ---
    def insert_document(
        self, row: NewDocumentRow, chunks: list[ChunkRow], entities: list[EntityMention]
    ) -> int:
        """Wstawia dokument z fragmentami i encjami w jednej transakcji. Zwraca id."""
        added_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._conn:
            cur = self._conn.execute(
                """INSERT INTO documents (title, source, file_type, authors, published, arxiv_id, file_path,
                       sha256, n_words, n_pages, added_at, text, lemmas_all, lemmas_filtered)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (row.title, row.source, row.file_type, row.authors, row.published, row.arxiv_id, row.file_path,
                 row.sha256, row.n_words, row.n_pages, added_at, row.text, row.lemmas_all, row.lemmas_filtered),
            )
            doc_id = int(cur.lastrowid)
            self._conn.executemany(
                """INSERT INTO chunks (doc_id, idx, start_char, end_char, text, lemmas_all, lemmas_filtered, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (doc_id, c.idx, c.start_char, c.end_char, c.text, c.lemmas_all, c.lemmas_filtered,
                     None if c.embedding is None else np.asarray(c.embedding, dtype=np.float32).tobytes())
                    for c in chunks
                ],
            )
            self._conn.executemany(
                """INSERT INTO entities (doc_id, text, label, lemma_key, start_char, end_char, model)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [(doc_id, e.text, e.label, e.lemma_key, e.start, e.end, e.model) for e in entities],
            )
        return doc_id

    def delete_document(self, doc_id: int) -> None:
        """Usuwa dokument (kaskadowo fragmenty i encje) oraz jego kopię w `files_dir`."""
        with self._lock, self._conn:
            row = self._conn.execute("SELECT file_path FROM documents WHERE id = ?", (doc_id,)).fetchone()
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        if row and row["file_path"] and self.files_dir is not None:
            path = Path(row["file_path"]).resolve()
            if path.is_relative_to(self.files_dir) and path.is_file():
                path.unlink()

    def set_embeddings(self, pairs: list[tuple[int, np.ndarray]]) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE chunks SET embedding = ? WHERE id = ?",
                [(np.asarray(vec, dtype=np.float32).tobytes(), chunk_id) for chunk_id, vec in pairs],
            )

    # --- odczyt ---
    def exists(self, sha256: str | None = None, arxiv_id: str | None = None) -> bool:
        with self._lock:
            if sha256 and self._conn.execute("SELECT 1 FROM documents WHERE sha256 = ?", (sha256,)).fetchone():
                return True
            if arxiv_id and self._conn.execute(
                "SELECT 1 FROM documents WHERE arxiv_id = ?", (arxiv_id,)
            ).fetchone():
                return True
        return False

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            rows = self._conn.execute(_INFO_SQL + " ORDER BY d.id").fetchall()
        return [_info(r) for r in rows]

    def get_document(self, doc_id: int) -> Document:
        with self._lock:
            info = self._conn.execute(_INFO_SQL + " WHERE d.id = ?", (doc_id,)).fetchone()
            if info is None:
                raise KeyError(f"Brak dokumentu o id {doc_id}")
            text = self._conn.execute("SELECT text FROM documents WHERE id = ?", (doc_id,)).fetchone()["text"]
            ents = self._conn.execute(
                "SELECT * FROM entities WHERE doc_id = ? AND model = 'spacy' ORDER BY start_char", (doc_id,)
            ).fetchall()
        return Document(info=_info(info), text=text, entities=[_mention(e) for e in ents])

    def all_docs_lemmas(self, kind: Literal["all", "filtered"]) -> list[tuple[int, str]]:
        column = {"all": "lemmas_all", "filtered": "lemmas_filtered"}[kind]
        with self._lock:
            rows = self._conn.execute(f"SELECT id, {column} FROM documents ORDER BY id").fetchall()
        return [(r[0], r[1]) for r in rows]

    def all_chunks(self) -> list[ChunkRow]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks ORDER BY doc_id, idx").fetchall()
        return [
            ChunkRow(
                idx=r["idx"], start_char=r["start_char"], end_char=r["end_char"], text=r["text"],
                lemmas_all=r["lemmas_all"], lemmas_filtered=r["lemmas_filtered"], id=r["id"], doc_id=r["doc_id"],
                embedding=None if r["embedding"] is None else np.frombuffer(r["embedding"], dtype=np.float32).copy(),
            )
            for r in rows
        ]

    def entities(self, doc_ids: set[int] | None = None) -> list[tuple[int, EntityMention]]:
        """Encje spaCy, opcjonalnie tylko z podanych dokumentów."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM entities WHERE model = 'spacy' ORDER BY doc_id, start_char"
            ).fetchall()
        return [(r["doc_id"], _mention(r)) for r in rows if doc_ids is None or r["doc_id"] in doc_ids]

    def doc_ids_with_entity(self, f: EntityFilter) -> set[int]:
        """Id dokumentów zawierających encję spełniającą filtr (klucz i/lub typ)."""
        sql = "SELECT DISTINCT doc_id FROM entities WHERE model = 'spacy'"
        params: list[str] = []
        if f.lemma_key:
            sql += " AND lemma_key = ?"
            params.append(f.lemma_key)
        if f.label:
            sql += " AND label = ?"
            params.append(f.label)
        with self._lock:
            return {r[0] for r in self._conn.execute(sql, params).fetchall()}
