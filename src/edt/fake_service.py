"""`FakeService`: implementacja `AppService` na danych w pamięci.

Służy do pracy nad GUI bez modeli i bazy (`uv run edt --fake`). Wyniki są
deterministyczne, a każda metoda wyszukiwania zwraca inną kolejność, żeby widok
porównawczy miał co pokazać.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from edt.models import (
    METHOD_PAIRS,
    AddReport,
    ComparisonResult,
    ComparisonRow,
    CorpusStats,
    Document,
    DocumentInfo,
    EntityFilter,
    EntityMention,
    EntityOccurrence,
    EntitySummary,
    NerComparison,
    ProgressFn,
    SearchHit,
    SearchMethod,
)

_SAMPLES: list[tuple[str, str, str, list[tuple[str, str]]]] = [
    (
        "Attention Is All You Need (sample)",
        "arxiv",
        "Researchers at Google Brain in Mountain View proposed the Transformer in June 2017. "
        "Ashish Vaswani and Noam Shazeer showed that attention alone can replace recurrent "
        "neural network layers. The model was trained on eight GPUs for 3.5 days.",
        [("Google Brain", "ORG"), ("Mountain View", "GPE"), ("June 2017", "DATE"),
         ("Ashish Vaswani", "PERSON"), ("Noam Shazeer", "PERSON"), ("3.5 days", "DATE")],
    ),
    (
        "Retrieval-Augmented Generation (sample)",
        "arxiv",
        "Patrick Lewis and colleagues at Facebook AI Research in London combined a neural "
        "retriever with a sequence-to-sequence generator in 2020. Retrieval-augmented models "
        "outperform parametric models on open-domain question answering.",
        [("Patrick Lewis", "PERSON"), ("Facebook AI Research", "ORG"), ("London", "GPE"), ("2020", "DATE")],
    ),
    (
        "BERT Pre-training (sample)",
        "arxiv",
        "Jacob Devlin at Google introduced BERT in October 2018. Bidirectional pre-training of a "
        "deep neural network improves named entity recognition and question answering benchmarks "
        "such as SQuAD.",
        [("Jacob Devlin", "PERSON"), ("Google", "ORG"), ("October 2018", "DATE"), ("SQuAD", "ORG")],
    ),
    (
        "Notatki z wykładu (sample)",
        "upload",
        "Lecture notes from Warsaw University of Technology, March 2024. TF-IDF weighs terms by "
        "frequency in a document and rarity in the corpus. Semantic search uses dense embeddings "
        "instead of exact keyword matching.",
        [("Warsaw University of Technology", "ORG"), ("March 2024", "DATE")],
    ),
]

# Inna kolejność indeksów dokumentów dla każdej metody.
_ORDERS: dict[SearchMethod, list[int]] = {
    SearchMethod.KEYWORD: [0, 2, 1, 3],
    SearchMethod.TFIDF: [2, 0, 3, 1],
    SearchMethod.SEMANTIC: [1, 0, 3, 2],
}


def _build_doc(doc_id: int, title: str, source: str, text: str, ents: list[tuple[str, str]]) -> Document:
    mentions = []
    for surface, label in ents:
        start = text.index(surface)
        mentions.append(EntityMention(surface, label, surface.lower(), start, start + len(surface)))
    info = DocumentInfo(
        id=doc_id,
        title=title,
        source=source,
        file_type="pdf" if source == "arxiv" else "txt",
        authors=", ".join(s for s, lab in ents if lab == "PERSON"),
        published="2024-01-01" if source == "arxiv" else None,
        arxiv_id=f"0000.{doc_id:05d}" if source == "arxiv" else None,
        n_words=len(text.split()),
        n_pages=1 if source == "arxiv" else None,
        n_entities=len(mentions),
        added_at="2026-12-16 12:00:00",
    )
    return Document(info=info, text=text, entities=mentions)


def _snippet(text: str, query: str, width: int = 120) -> str:
    pos = 0
    for word in query.lower().split():
        found = text.lower().find(word)
        if found >= 0:
            pos = found
            break
    start = max(0, pos - width // 2)
    piece = text[start:start + width]
    return ("…" if start else "") + piece + ("…" if start + width < len(text) else "")


class FakeService:
    """Dane przykładowe w pamięci. `delay` symuluje czas pracy modeli (sekundy)."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self._docs: dict[int, Document] = {
            i + 1: _build_doc(i + 1, *sample) for i, sample in enumerate(_SAMPLES)
        }
        self._next_id = len(self._docs) + 1

    def _wait(self) -> None:
        if self.delay:
            time.sleep(self.delay)

    # --- baza dokumentów ---
    def list_documents(self) -> list[DocumentInfo]:
        return [d.info for d in self._docs.values()]

    def get_document(self, doc_id: int) -> Document:
        return self._docs[doc_id]

    def add_files(self, paths: list[Path], progress: ProgressFn | None = None) -> AddReport:
        added = []
        for i, path in enumerate(paths, start=1):
            self._wait()
            text = f"Placeholder text for {Path(path).name}. Added by FakeService."
            doc = _build_doc(self._next_id, Path(path).stem, "upload", text, [])
            self._docs[self._next_id] = doc
            self._next_id += 1
            added.append(doc.info)
            if progress:
                progress(i, len(paths), Path(path).name)
        return AddReport(added=added, skipped=[], errors=[])

    def import_arxiv(self, query: str, max_results: int, progress: ProgressFn | None = None) -> AddReport:
        paths = [Path(f"arxiv_{query.replace(' ', '_')}_{i}.pdf") for i in range(max_results)]
        return self.add_files(paths, progress)

    def delete_document(self, doc_id: int) -> None:
        self._docs.pop(doc_id, None)

    # --- wyszukiwanie ---
    def _allowed(self, f: EntityFilter | None) -> set[int]:
        if f is None or f.is_empty:
            return set(self._docs)
        return {
            doc_id
            for doc_id, d in self._docs.items()
            if any(
                (not f.lemma_key or e.lemma_key == f.lemma_key) and (not f.label or e.label == f.label)
                for e in d.entities
            )
        }

    def search(
        self,
        query: str,
        method: SearchMethod,
        top_k: int = 10,
        entity_filter: EntityFilter | None = None,
        lemma_mode: bool = True,
    ) -> list[SearchHit]:
        self._wait()
        allowed = self._allowed(entity_filter)
        ids = sorted(self._docs)
        order = [ids[i] for i in _ORDERS[method] if i < len(ids)] + ids[len(_ORDERS[method]):]
        order = [i for i in order if i in allowed][:top_k]
        hits = []
        for rank, doc_id in enumerate(order, start=1):
            d = self._docs[doc_id]
            score = float(10 - rank) if method is SearchMethod.KEYWORD else round(0.9 / rank, 3)
            hits.append(SearchHit(doc_id, d.info.title, score, _snippet(d.text, query), rank))
        return hits

    def compare(
        self,
        query: str,
        top_k: int = 10,
        entity_filter: EntityFilter | None = None,
        lemma_mode: bool = True,
    ) -> ComparisonResult:
        hits = {m: self.search(query, m, top_k, entity_filter, lemma_mode) for m in SearchMethod}
        ranks: dict[int, dict[SearchMethod, int | None]] = {}
        titles: dict[int, str] = {}
        for m, hs in hits.items():
            for h in hs:
                ranks.setdefault(h.doc_id, {mm: None for mm in SearchMethod})[m] = h.rank
                titles[h.doc_id] = h.title
        rows = sorted(
            (ComparisonRow(doc_id, titles[doc_id], r) for doc_id, r in ranks.items()),
            key=lambda row: (min(v for v in row.ranks.values() if v is not None), row.title),
        )
        sets = {m: {h.doc_id for h in hs} for m, hs in hits.items()}
        overlap = {(a, b): len(sets[a] & sets[b]) for a, b in METHOD_PAIRS}
        jaccard = {
            (a, b): (len(sets[a] & sets[b]) / len(sets[a] | sets[b])) if sets[a] | sets[b] else 0.0
            for a, b in METHOD_PAIRS
        }
        return ComparisonResult(query, top_k, hits, rows, overlap, jaccard)

    # --- encje ---
    def _all_mentions(self) -> list[tuple[int, EntityMention]]:
        return [(doc_id, e) for doc_id, d in self._docs.items() for e in d.entities]

    def entity_labels(self) -> list[str]:
        return sorted({e.label for _, e in self._all_mentions()})

    def list_entities(
        self, label: str | None = None, text_query: str | None = None, limit: int = 500
    ) -> list[EntitySummary]:
        mentions: Counter[tuple[str, str]] = Counter()
        docs: dict[tuple[str, str], set[int]] = {}
        surface: dict[tuple[str, str], str] = {}
        for doc_id, e in self._all_mentions():
            if label and e.label != label:
                continue
            if text_query and text_query.lower() not in e.lemma_key:
                continue
            key = (e.lemma_key, e.label)
            mentions[key] += 1
            docs.setdefault(key, set()).add(doc_id)
            surface[key] = e.text
        out = [EntitySummary(k[0], k[1], surface[k], n, len(docs[k])) for k, n in mentions.items()]
        out.sort(key=lambda s: (-s.n_mentions, s.lemma_key))
        return out[:limit]

    def documents_with_entity(self, lemma_key: str, label: str) -> list[EntityOccurrence]:
        out = []
        for doc_id, d in self._docs.items():
            ms = [e for e in d.entities if e.lemma_key == lemma_key and e.label == label]
            if ms:
                snippets = [d.text[max(0, e.start - 80):e.end + 80] for e in ms[:3]]
                out.append(EntityOccurrence(doc_id, d.info.title, len(ms), snippets))
        return out

    def top_entities(self, labels: list[str], n: int = 10) -> dict[str, list[EntitySummary]]:
        return {lab: self.list_entities(label=lab)[:n] for lab in labels}

    def compare_ner(self, doc_id: int) -> NerComparison:
        self._wait()
        d = self._docs[doc_id]
        counts = Counter(e.label for e in d.entities)
        hf = Counter({"PER": counts.get("PERSON", 0), "ORG": counts.get("ORG", 0), "LOC": counts.get("GPE", 0)})
        return NerComparison(
            doc_id=doc_id,
            spacy_counts=dict(counts),
            hf_counts=dict(hf),
            agreed=sum(hf.values()),
            only_spacy=sorted(f"{e.text} ({e.label})" for e in d.entities if e.label == "DATE"),
            only_hf=[],
        )

    # --- statystyki ---
    def stats(self) -> CorpusStats:
        infos = self.list_documents()
        lengths = [i.n_words for i in infos]
        words = Counter(
            w.strip(".,").lower() for d in self._docs.values() for w in d.text.split() if len(w) > 4
        )
        return CorpusStats(
            n_docs=len(infos),
            n_words_total=sum(lengths),
            words_min=min(lengths, default=0),
            words_max=max(lengths, default=0),
            words_mean=(sum(lengths) / len(lengths)) if lengths else 0.0,
            doc_lengths=lengths,
            top_terms=words.most_common(20),
            label_counts=dict(Counter(e.label for _, e in self._all_mentions())),
            source_counts=dict(Counter(i.source for i in infos)),
        )
