"""Bezpieczna ekstrakcja warstwy tekstowej PDF oraz plików TXT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz

from edt.ingest.clean import clean_text


@dataclass(frozen=True)
class RawDocument:
    title: str
    authors: str
    text: str
    n_pages: int | None
    file_type: str


class ExtractionError(Exception):
    """Dokumentu nie można dodać do korpusu (np. skan bez OCR)."""


def _extract_pdf(path: Path, *, remove_references: bool) -> RawDocument:
    try:
        with fitz.open(path) as pdf:
            if pdf.needs_pass:
                raise ExtractionError("PDF zabezpieczony hasłem")
            pages = [page.get_text("text") for page in pdf]
            metadata = pdf.metadata or {}
            raw_text = "\n\n".join(pages)
            title = (metadata.get("title") or "").strip()
            if not title:
                title = next((line.strip() for line in raw_text.splitlines() if line.strip()), path.stem)
            authors = (metadata.get("author") or "").strip()
            n_pages = len(pdf)
    except ExtractionError:
        raise
    except (fitz.FileDataError, fitz.EmptyFileError, ValueError, RuntimeError) as exc:
        raise ExtractionError(f"Nie można odczytać PDF: {exc}") from exc

    return RawDocument(
        title=title[:200], authors=authors, text=clean_text(raw_text, strip_references=remove_references),
        n_pages=n_pages, file_type="pdf",
    )


def _extract_txt(path: Path, *, remove_references: bool) -> RawDocument:
    data = path.read_bytes()
    try:
        raw_text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            raw_text = data.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ExtractionError("Nie można odczytać TXT jako UTF-8 ani CP1252") from exc
    return RawDocument(
        title=path.stem[:200], authors="", text=clean_text(raw_text, strip_references=remove_references),
        n_pages=None, file_type="txt",
    )


def extract(path: Path, *, strip_references: bool = True) -> RawDocument:
    """Odczytaj i wyczyść dokument. Bez tekstu/nieobsługiwane pliki odrzuć.

    PDF musi posiadać warstwę tekstową; OCR celowo nie jest wykonywany.
    """
    path = Path(path)
    extension = path.suffix.lower()
    if extension == ".pdf":
        doc = _extract_pdf(path, remove_references=strip_references)
    elif extension == ".txt":
        doc = _extract_txt(path, remove_references=strip_references)
    else:
        raise ExtractionError("Nieobsługiwany typ pliku")
    if len(doc.text.strip()) < 50:
        raise ExtractionError("Brak tekstu w pliku (skan?)")
    return doc
