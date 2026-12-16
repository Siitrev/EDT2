"""Ustawienia aplikacji: ścieżki danych, nazwy modeli, parametry fragmentacji."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPACY_MODEL = "en_core_web_sm"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    files_dir: Path
    spacy_model: str
    embed_model: str
    hf_ner_model: str
    chunk_words: int = 200
    chunk_stride: int = 150
    strip_references: bool = True


def load_settings(data_dir: Path | None = None) -> Settings:
    """Buduje ustawienia i tworzy katalogi danych.

    Kolejność dla katalogu danych: argument, zmienna ``EDT_DATA_DIR``, ``<projekt>/data``.
    """
    if data_dir is None:
        env_dir = os.environ.get("EDT_DATA_DIR")
        data_dir = Path(env_dir) if env_dir else PROJECT_ROOT / "data"
    data_dir = Path(data_dir)
    files_dir = data_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "edt.db",
        files_dir=files_dir,
        spacy_model=os.environ.get("EDT_SPACY_MODEL", DEFAULT_SPACY_MODEL),
        embed_model="intfloat/multilingual-e5-base",
        hf_ner_model="dslim/bert-base-NER",
    )
