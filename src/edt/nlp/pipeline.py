from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

from edt.models import EntityMention

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Span

    from edt.ingest.chunker import Chunk


MAX_BLOCK_CHARS = 5_000

JUNK_ENTITY_KEYS = frozenset({
    "fig", "figs", "figure", "figures", "al", "et al", "et", "eq", "eqs", "equation",
    "vol", "phys", "rev", "lett", "tab", "table", "sec", "section", "ref", "refs",
    "appendix", "app", "lemma", "theorem", "thm", "proof", "algorithm", "alg", "def",
    "cf", "ibid", "pp", "no", "arxiv", "preprint", "proc", "conf", "suppl",
})


def is_junk_entity(key: str, label: str, text: str) -> bool:
    if key in JUNK_ENTITY_KEYS:
        return True
    if label == "PERSON" and " " not in key:
        core = text.strip().rstrip(".")
        if len(core) <= 2 or (core.isupper() and len(core) <= 4):
            return True
    return False


@dataclass(frozen=True)
class Analysis:
    lemmas_all: str
    lemmas_filtered: str
    chunk_lemmas: list[tuple[str, str]]
    entities: list[EntityMention]


def _iter_text_blocks(text: str, max_chars: int = MAX_BLOCK_CHARS) -> Iterator[tuple[str, int]]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            paragraph = text.rfind("\n\n", start + 1, end)
            if paragraph != -1:
                end = paragraph + 2
            else:
                for pos in range(end - 1, start, -1):
                    if text[pos].isspace():
                        end = pos + 1
                        break
        yield text[start:end], start
        start = end


def _token_lemma(token) -> str:
    if token.is_punct or token.is_space:
        return ""
    return token.lemma_.lower()


def _is_filtered(token, lemma: str) -> bool:
    return (
        bool(lemma)
        and not token.is_stop
        and len(lemma) >= 2
        and any(ch.isalpha() for ch in lemma)
    )


def normalize_entity(span: Span) -> str:
    lemmas: list[str] = []
    for tok in span:
        if tok.is_punct or tok.is_space:
            continue
        lemma = tok.lemma_.lower().strip()
        if lemma in {"'s", "’s", "'", "’"}:
            continue
        if lemma.endswith(("'s", "’s")):
            lemma = lemma[:-2]
        if lemma:
            lemmas.append(lemma)

    if lemmas and lemmas[0] == "the":
        lemmas.pop(0)
    while len(lemmas) > 1 and lemmas[-1] in {"et", "al", "al."}:
        lemmas.pop()
    return " ".join(lemmas).strip()


class NlpPipeline:
    def __init__(self, model: str):
        self.model_name = model
        self._nlp: Language | None = None

    @property
    def nlp(self) -> Language:
        if self._nlp is None:
            import spacy

            self._nlp = spacy.load(self.model_name)
        return self._nlp

    normalize_entity = staticmethod(normalize_entity)

    def lemmatize_query(self, text: str) -> tuple[list[str], list[str]]:
        all_lemmas: list[str] = []
        filtered: list[str] = []
        for token in self.nlp(text):
            lemma = _token_lemma(token)
            if not lemma:
                continue
            all_lemmas.append(lemma)
            if _is_filtered(token, lemma):
                filtered.append(lemma)
        return all_lemmas, filtered

    def analyze(self, text: str, chunks: list[Chunk]) -> Analysis:
        all_lemmas: list[str] = []
        filtered_lemmas: list[str] = []
        chunk_all: list[list[str]] = [[] for _ in chunks]
        chunk_filtered: list[list[str]] = [[] for _ in chunks]
        entities: list[EntityMention] = []

        ordered = sorted(enumerate(chunks), key=lambda pair: pair[1].start)
        active: list[tuple[int, Chunk]] = []
        next_chunk = 0

        for doc, block_start in self.nlp.pipe(_iter_text_blocks(text), as_tuples=True, batch_size=16):
            for token in doc:
                lemma = _token_lemma(token)
                if not lemma:
                    continue
                token_start = block_start + token.idx
                all_lemmas.append(lemma)
                keep_filtered = _is_filtered(token, lemma)
                if keep_filtered:
                    filtered_lemmas.append(lemma)

                while next_chunk < len(ordered) and ordered[next_chunk][1].start <= token_start:
                    active.append(ordered[next_chunk])
                    next_chunk += 1
                active = [(i, ch) for i, ch in active if token_start < ch.end]
                for index, _ in active:
                    chunk_all[index].append(lemma)
                    if keep_filtered:
                        chunk_filtered[index].append(lemma)

            for ent in doc.ents:
                key = normalize_entity(ent)
                if len(key) <= 1 or is_junk_entity(key, ent.label_, ent.text):
                    continue
                start = block_start + ent.start_char
                end = block_start + ent.end_char
                entities.append(
                    EntityMention(
                        text=text[start:end],
                        label=ent.label_,
                        lemma_key=key,
                        start=start,
                        end=end,
                        model="spacy",
                    )
                )

        return Analysis(
            lemmas_all=" ".join(all_lemmas),
            lemmas_filtered=" ".join(filtered_lemmas),
            chunk_lemmas=[
                (" ".join(chunk_all[i]), " ".join(chunk_filtered[i]))
                for i in range(len(chunks))
            ],
            entities=entities,
        )
