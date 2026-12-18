"""Czyszczenie tekstów naukowych bez utraty granic akapitów."""

from __future__ import annotations

import re
import unicodedata

_REFERENCES_HEADER = re.compile(
    r"^[ \t]*(?:(?:\d{1,2}|[IVXLC]{1,6})\.?[ \t]+)?"
    r"(?:References(?:[ \t]+and[ \t]+Notes)?|Bibliography|Literature[ \t]+Cited)[ \t]*:?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
_BRACKET_ENTRY = re.compile(r"^[ \t]*\[(\d{1,3})\][ \t]+\S", re.MULTILINE)
MIN_REFERENCE_RUN = 5
LAST_ENTRY_MAX_CHARS = 300


def _bracket_reference_span(text: str) -> tuple[int, int] | None:
    """Zakres najdłuższej serii kolejnych pozycji ``[1] [2] [3] …`` na początku linii.

    Artykuły w stylu APS/REVTeX nie mają nagłówka "References", a po bibliografii
    bywa jeszcze suplement, więc wycinamy tylko samą serię pozycji.
    """
    best: list[re.Match[str]] = []
    run: list[re.Match[str]] = []
    for m in _BRACKET_ENTRY.finditer(text):
        number = int(m.group(1))
        # Dopuszczamy lukę 1 pozycji (zgubioną przy ekstrakcji PDF).
        if run and 1 <= number - int(run[-1].group(1)) <= 2:
            run.append(m)
        else:
            run = [m] if number <= 2 else []
        if len(run) > len(best):
            best = list(run)
    if len(best) < MIN_REFERENCE_RUN:
        return None
    start = best[0].start()
    last = best[-1].start()
    blank = text.find("\n\n", last)
    if blank != -1 and blank - last <= LAST_ENTRY_MAX_CHARS:
        end = blank
    else:
        line_end = text.find("\n", min(last + LAST_ENTRY_MAX_CHARS, len(text)))
        end = len(text) if line_end == -1 else line_end
    return start, end


def _strip_reference_section(text: str) -> str:
    """Usuń bibliografię.

    1. Od ostatniego nagłówka "References" w drugiej połowie tekstu do końca.
       Wcześniejsze nagłówki (spis treści, cytowany fragment) zostają.
    2. Bez takiego nagłówka: seria pozycji ``[n]`` zaczynających linie,
       z zachowaniem tekstu po niej (np. suplementu).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_REFERENCES_HEADER.finditer(text))
    if matches and matches[-1].start() >= len(text) / 2:
        return text[: matches[-1].start()].rstrip()
    span = _bracket_reference_span(text)
    if span is not None:
        start, end = span
        return (text[:start].rstrip() + "\n\n" + text[end:].lstrip()).strip()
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
