from pathlib import Path

from edt.fake_service import FakeService
from edt.models import AddReport, EntityFilter, SearchMethod


def test_fake_service_contract():
    s = FakeService()
    docs = s.list_documents()
    assert len(docs) >= 3

    d = s.get_document(docs[0].id)
    assert d.entities
    for e in d.entities:
        assert d.text[e.start:e.end] == e.text

    r = s.compare("neural network", top_k=3)
    assert set(r.hits) == set(SearchMethod)
    assert len(r.overlap) == 3 and len(r.jaccard) == 3
    assert all(len(h) <= 3 for h in r.hits.values())

    hits = s.search("x", SearchMethod.TFIDF)
    assert hits[0].rank == 1

    assert s.stats().n_docs == len(docs)

    s.delete_document(docs[0].id)
    assert len(s.list_documents()) == len(docs) - 1


def test_fake_rankings_differ_between_methods():
    r = FakeService().compare("anything", top_k=4)
    orders = {m: [h.doc_id for h in hits] for m, hits in r.hits.items()}
    assert len({tuple(o) for o in orders.values()}) > 1


def test_fake_entity_filter_restricts_results():
    s = FakeService()
    label = s.entity_labels()[0]
    allowed = {o.doc_id for e in s.list_entities(label=label) for o in s.documents_with_entity(e.lemma_key, label)}
    hits = s.search("x", SearchMethod.KEYWORD, top_k=50, entity_filter=EntityFilter(label=label))
    assert hits and {h.doc_id for h in hits} <= allowed


def test_fake_add_files_reports_progress():
    calls = []
    rep = FakeService().add_files([Path("a.pdf"), Path("b.txt")], progress=lambda d, t, m: calls.append((d, t)))
    assert isinstance(rep, AddReport)
    assert len(rep.added) == 2 and calls[-1] == (2, 2)


def test_fake_top_entities_per_label():
    s = FakeService()
    top = s.top_entities(["PERSON", "ORG"], n=2)
    assert set(top) == {"PERSON", "ORG"}
    assert all(len(v) <= 2 for v in top.values())
