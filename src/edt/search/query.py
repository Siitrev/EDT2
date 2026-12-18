"""Parser prostych zapytań z frazami, AND i OR.

Reprezentacja ``groups``: grupy OR -> termy AND -> słowa termu.
Niezamknięty cudzysłów obejmuje pozostałą część zapytania.
Operatory są rozpoznawane wyłącznie jako samodzielne tokeny wielkimi literami.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedQuery:
    groups: list[list[list[str]]]


def parse_query(q: str) -> ParsedQuery:
    """Parsuje ``\"deep learning\" OR network AND transformer``.

    Każda niepusta grupa oznacza koniunkcję termów. Puste segmenty po
    ``OR`` są pomijane, by nie traktować ich jako dopasowania wszystkiego.
    """
    groups: list[list[list[str]]] = []
    current: list[list[str]] = []
    pos = 0

    while pos < len(q):
        if q[pos].isspace():
            pos += 1
            continue

        if q[pos] == '"':
            pos += 1
            closing = q.find('"', pos)
            if closing == -1:
                phrase = q[pos:]
                pos = len(q)
            else:
                phrase = q[pos:closing]
                pos = closing + 1
            # Quoted operators ("OR") are ordinary search terms.
            words = [word.lower() for word in re.findall(r"\S+", phrase)]
            if words:
                current.append(words)
            continue

        end = pos
        while end < len(q) and not q[end].isspace() and q[end] != '"':
            end += 1
        token = q[pos:end]
        pos = end

        if token == "OR":
            if current:
                groups.append(current)
            current = []
        elif token == "AND":
            continue
        elif token:
            current.append([token.lower()])

    if current:
        groups.append(current)
    return ParsedQuery(groups)
