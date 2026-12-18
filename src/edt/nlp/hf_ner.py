"""Porównywanie encji spaCy z modelem Hugging Face (bez zależności od GUI).

Model transformers jest ładowany dopiero przy pierwszym wywołaniu ``predict``.
Offsety encji zawsze odnoszą się do oryginalnego tekstu dokumentu.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator

from edt.models import EntityMention, NerComparison

MAX_HF_BLOCK_CHARS = 2_000

# Wspólny, uproszczony zestaw typów dla modeli spaCy i dslim/bert-base-NER.
COARSE: dict[str, str] = {
    "PERSON": "PER",
    "ORG": "ORG",
    "GPE": "LOC",
    "LOC": "LOC",
    "FAC": "LOC",
    "NORP": "MISC",
    "PRODUCT": "MISC",
    "EVENT": "MISC",
    "WORK_OF_ART": "MISC",
    "LAW": "MISC",
    "LANGUAGE": "MISC",
}
HF_LABELS = frozenset({"PER", "ORG", "LOC", "MISC"})


def _blocks(text: str, max_chars: int = MAX_HF_BLOCK_CHARS) -> Iterator[tuple[str, int]]:
    """Dziel tekst bez utraty znaków; preferuj granice białych znaków.

    Wyjątkowo długie słowo dzielimy w miejscu twardego limitu.
    """
    if max_chars < 1:
        raise ValueError("max_chars musi być dodatnie")
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text) and not text[end - 1].isspace():
            split = next((p for p in range(end - 1, start, -1) if text[p].isspace()), None)
            if split is not None:
                end = split + 1
        yield text[start:end], start
        start = end


def _coarse_label(label: str) -> str | None:
    # W razie pipeline bez agregacji obsłuż również prefiksy BIO.
    label = re.sub(r"^[BI]-", "", label)
    return COARSE.get(label, label if label in HF_LABELS else None)


class HfNer:
    """Leniwy pipeline transformers; ``predict`` obsługuje długie teksty."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            import torch
            from transformers import pipeline

            self._pipeline = pipeline(
                "ner",
                model=self.model_name,
                tokenizer=self.model_name,
                aggregation_strategy="simple",
                device=0 if torch.cuda.is_available() else -1,
            )
        return self._pipeline

    def predict(self, text: str) -> list[EntityMention]:
        if not text.strip():
            return []

        mentions: list[EntityMention] = []
        model = self.pipeline
        for block, offset in _blocks(text):
            for found in model(block):
                try:
                    start, end = int(found["start"]), int(found["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                if start < 0 or end > len(block) or start >= end:
                    continue
                label = str(found.get("entity_group") or found.get("entity") or "")
                label = re.sub(r"^[BI]-", "", label)
                if not label:
                    continue
                # Powierzchnia pobrana z oryginału, nie z "word" (może mieć ##).
                surface = block[start:end]
                key = re.sub(r"\s+", " ", surface).strip().lower()
                if not key:
                    continue
                mentions.append(
                    EntityMention(
                        text=surface,
                        label=label,
                        lemma_key=key,
                        start=offset + start,
                        end=offset + end,
                        model="hf",
                    )
                )
        return mentions


def compare_ner(
    spacy_ents: list[EntityMention], hf_ents: list[EntityMention], doc_id: int,
) -> NerComparison:
    """Porównaj encje po wspólnym typie i nakładających się zakresach.

    Każde wystąpienie po obu stronach może zostać sparowane tylko raz.
    Przez ścieżki powiększające maksymalizujemy liczbę zgodności również
    przy niejednoznacznych nakładających się zakresach.
    """
    spacy = [(e, label) for e in spacy_ents if (label := _coarse_label(e.label))]
    hf = [(e, label) for e in hf_ents if (label := _coarse_label(e.label))]

    spacy_counts = dict(sorted(Counter(label for _, label in spacy).items()))
    hf_counts = dict(sorted(Counter(label for _, label in hf).items()))

    neighbours: list[list[int]] = []
    for mention, label in spacy:
        compatible = [
            (j, min(mention.end, other.end) - max(mention.start, other.start))
            for j, (other, other_label) in enumerate(hf)
            if label == other_label and mention.start < other.end and other.start < mention.end
        ]
        # Największe nakładanie jako pierwsze; deterministyczne przy remisie.
        neighbours.append([j for j, _ in sorted(compatible, key=lambda x: (-x[1], x[0]))])

    matched_hf_to_spacy: dict[int, int] = {}

    def augment(i: int, visited: set[int]) -> bool:
        for j in neighbours[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched_hf_to_spacy or augment(matched_hf_to_spacy[j], visited):
                matched_hf_to_spacy[j] = i
                return True
        return False

    for i in range(len(spacy)):
        augment(i, set())

    paired_spacy = set(matched_hf_to_spacy.values())
    paired_hf = set(matched_hf_to_spacy)
    only_spacy = sorted({
        f"{mention.text} ({label})"
        for i, (mention, label) in enumerate(spacy) if i not in paired_spacy
    })
    only_hf = sorted({
        f"{mention.text} ({label})"
        for j, (mention, label) in enumerate(hf) if j not in paired_hf
    })
    return NerComparison(
        doc_id=doc_id,
        spacy_counts=spacy_counts,
        hf_counts=hf_counts,
        agreed=len(matched_hf_to_spacy),
        only_spacy=only_spacy,
        only_hf=only_hf,
    )
