import sqlite3

import numpy as np
import pytest

from edt.models import EntityFilter, EntityMention
from edt.storage.db import ChunkRow, Database, NewDocumentRow

TEXT = "Google hired Alice Smith in London. OpenAI is based in San Francisco."


def _row(**kw) -> NewDocumentRow:
    base = dict(
        title="Doc", source="upload", file_type="txt", authors="", published=None,
        arxiv_id=None, file_path=None, sha256="sha-1", n_words=12, n_pages=None,
        text=TEXT, lemmas_all="google hire alice smith in london", lemmas_filtered="google hire alice smith london",
    )
    base.update(kw)
    return NewDocumentRow(**base)


def _chunks() -> list[ChunkRow]:
    return [
        ChunkRow(idx=0, start_char=0, end_char=35, text=TEXT[:35], lemmas_all="a", lemmas_filtered="a"),
        ChunkRow(idx=1, start_char=36, end_char=len(TEXT), text=TEXT[36:], lemmas_all="b", lemmas_filtered="b"),
    ]


def _ents() -> list[EntityMention]:
    return [
        EntityMention("Google", "ORG", "google", 0, 6),
        EntityMention("Alice Smith", "PERSON", "alice smith", 13, 24),
        EntityMention("London", "GPE", "london", 28, 34),
        EntityMention("OpenAI", "ORG", "openai", 36, 42),
    ]


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "t.db", files_dir=tmp_path / "files")
    yield database
    database.close()


def test_insert_and_get_roundtrip(db):
    doc_id = db.insert_document(_row(), _chunks(), _ents())
    d = db.get_document(doc_id)
    assert d.text == TEXT
    assert d.info.title == "Doc" and d.info.n_entities == 4
    assert {e.text for e in d.entities} == {"Google", "Alice Smith", "London", "OpenAI"}
    assert all(d.text[e.start:e.end] == e.text for e in d.entities)
    assert [c.idx for c in db.all_chunks()] == [0, 1]
    assert db.list_documents()[0].id == doc_id


def test_delete_cascades(db, tmp_path):
    f = tmp_path / "files" / "x.txt"
    f.parent.mkdir(exist_ok=True)
    f.write_text("x")
    doc_id = db.insert_document(_row(file_path=str(f)), _chunks(), _ents())
    db.delete_document(doc_id)
    assert db.list_documents() == []
    assert db.all_chunks() == []
    assert db.entities() == []
    assert not f.exists()


def test_delete_keeps_file_outside_files_dir(db, tmp_path):
    f = tmp_path / "outside.txt"
    f.write_text("x")
    doc_id = db.insert_document(_row(file_path=str(f)), _chunks(), _ents())
    db.delete_document(doc_id)
    assert f.exists()


def test_exists_by_sha_and_arxiv(db):
    db.insert_document(_row(arxiv_id="2401.00001"), _chunks(), _ents())
    assert db.exists(sha256="sha-1")
    assert db.exists(arxiv_id="2401.00001")
    assert not db.exists(sha256="other")
    assert not db.exists(arxiv_id="9999.99999")


def test_duplicate_sha_raises_integrity_error(db):
    db.insert_document(_row(), _chunks(), _ents())
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_document(_row(), _chunks(), _ents())
    assert len(db.list_documents()) == 1


def test_doc_ids_with_entity_by_label_and_key(db):
    a = db.insert_document(_row(), _chunks(), _ents())
    b = db.insert_document(
        _row(sha256="sha-2", text="Bob met Google."), [],
        [EntityMention("Bob", "PERSON", "bob", 0, 3), EntityMention("Google", "ORG", "google", 8, 14)],
    )
    assert db.doc_ids_with_entity(EntityFilter(label="GPE")) == {a}
    assert db.doc_ids_with_entity(EntityFilter(lemma_key="google")) == {a, b}
    assert db.doc_ids_with_entity(EntityFilter(lemma_key="google", label="PERSON")) == set()
    assert db.doc_ids_with_entity(EntityFilter(lemma_key="bob", label="PERSON")) == {b}


def test_embeddings_roundtrip_float32(db):
    db.insert_document(_row(), _chunks(), _ents())
    chunks = db.all_chunks()
    assert all(c.embedding is None for c in chunks)
    vecs = [np.random.rand(8).astype(np.float64) for _ in chunks]
    db.set_embeddings([(c.id, v) for c, v in zip(chunks, vecs)])
    got = db.all_chunks()
    assert all(g.embedding.dtype == np.float32 for g in got)
    assert all(np.allclose(g.embedding, v) for g, v in zip(got, vecs))


def test_all_docs_lemmas(db):
    doc_id = db.insert_document(_row(), _chunks(), _ents())
    assert db.all_docs_lemmas("filtered") == [(doc_id, "google hire alice smith london")]
    assert db.all_docs_lemmas("all") == [(doc_id, "google hire alice smith in london")]


def test_entities_filtered_by_doc_ids(db):
    a = db.insert_document(_row(), _chunks(), _ents())
    db.insert_document(_row(sha256="sha-2", text="Bob"), [], [EntityMention("Bob", "PERSON", "bob", 0, 3)])
    assert {e.text for _, e in db.entities({a})} == {"Google", "Alice Smith", "London", "OpenAI"}
    assert len(db.entities()) == 5
