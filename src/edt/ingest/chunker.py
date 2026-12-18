from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    idx: int
    start: int
    end: int
    text: str


def make_chunks(text: str, words: int = 200, stride: int = 150) -> list[Chunk]:
    if words <= 0 or stride <= 0:
        raise ValueError("Liczba słów i krok fragmentacji muszą być dodatnie")

    tokens = list(re.finditer(r"\S+", text))
    chunks: list[Chunk] = []
    for first in range(0, len(tokens), stride):
        last = min(first + words, len(tokens)) - 1
        start, end = tokens[first].start(), tokens[last].end()
        chunks.append(Chunk(idx=len(chunks), start=start, end=end, text=text[start:end]))
        if last == len(tokens) - 1:
            break
    return chunks
