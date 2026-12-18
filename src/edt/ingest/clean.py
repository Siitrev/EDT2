"""Czyszczenie tekstów naukowych bez utraty granic akapitów."""

from __future__ import annotations

import re
import unicodedata

_REFERENCES_HEADER = re.compile(
    r"^[ \t]*(?:References|Bibliography)[ \t]*$", re.MULTILINE | re.IGNORECASE
)


def _strip_reference_section(text: str) -> str:
    """Usuń bibliografię od ostatniego nagłówka w drugiej połowie tekstu.

    Nie usuwaj nagłówków ``References`` umieszczonych wcześniej (np. w spisie
    treści lub w przytoczonym fragmencie artykułu).
    """
    # Różne systemy używają \n, \r\n lub \r jako końca linii.
    # Normalizuj przed dopasowaniem nagłówka (istotne na Windows).
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_REFERENCES_HEADER.finditer(text))
    if matches and matches[-1].start() >= len(text) / 2:
        return text[: matches[-1].start()].rstrip()
    return text


def strip_references(text: str) -> str:
    """Publiczny interfejs do usuwania końcowej bibliografii."""
    return _strip_reference_section(text)


def clean_text(text: str, strip_references: bool = True) -> str:
    """Usuń artefakty ekstrakcji, zachowując separatory akapitów ``\\n\\n``.

    Bibliografię obcinamy *przed* scaleniem linii, bo detekcja opiera się na
    nagłówku zajmującym cały wiersz.
    """
    if strip_references:
        text = _strip_reference_section(text)

    # Najpierw normalizujemy końce linii, bez gubienia akapitów.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )
    # Dzielenie wyrazu na końcu wiersza w PDF: "neu-\nral" -> "neural".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[^\S\n]+", " ", text)  # także tabulatory
    text = re.sub(r" *\n *", "\n", text)
    # 2+ nowych linii to akapit; pojedyncza jest tylko zawinięciem.
    # Bez sztucznych znaczników w środku, które mogłyby wystąpić w źródle.
    paragraphs = re.split(r"\n{2,}", text)
    text = "\n\n".join(re.sub(r" +", " ", p.replace("\n", " ")).strip() for p in paragraphs)
    return text.strip()
