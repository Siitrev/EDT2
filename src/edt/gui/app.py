"""Główne okno aplikacji i punkt wejścia `edt`."""

from __future__ import annotations

import argparse
import tkinter as tk
from tkinter import messagebox, ttk

from edt.gui.document_window import DocumentWindow, open_document_window
from edt.gui.documents_tab import DocumentsTab
from edt.gui.ner_tab import NerTab
from edt.gui.runner import BackgroundRunner
from edt.gui.search_tab import SearchTab
from edt.gui.stats_tab import StatsTab
from edt.service import AppService


class MainWindow:
    def __init__(self, root: tk.Tk, service: AppService, status_note: str = "") -> None:
        self.root = root
        self.service = service
        self.runner = BackgroundRunner(root)
        self._status_note = status_note
        self._loading_models = False
        root.title("EDT — baza dokumentów, wyszukiwanie, NER")
        root.geometry("1280x860")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)
        self.documents_tab = DocumentsTab(self.notebook, self)
        self.search_tab = SearchTab(self.notebook, self)
        self.ner_tab = NerTab(self.notebook, self)
        self.stats_tab = StatsTab(self.notebook, self)
        self.notebook.add(self.documents_tab, text="Baza dokumentów")
        self.notebook.add(self.search_tab, text="Wyszukiwarka")
        self.notebook.add(self.ner_tab, text="Encje NER")
        self.notebook.add(self.stats_tab, text="Statystyki")
        self.status_var = tk.StringVar()
        ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(6, 2)).pack(
            fill="x", side="bottom"
        )
        self.runner.add_busy_listener(self._on_busy)
        self._on_busy(False)

        # Task 7: modelem zarządza serwis, a ciężki spacy.load wykonuje się
        # poza wątkiem Tk. Kolejne wywołania GUI korzystają z tego samego
        # jednowątkowego BackgroundRunner, więc nie ma wyścigu przy inicjalizacji.
        initialize = getattr(service, "initialize_models", None)
        if callable(initialize):
            self._loading_models = True
            self.runner.submit(initialize, self._models_loaded, self._models_failed)
        self.corpus_changed()

    def _models_loaded(self, _result: None) -> None:
        self._loading_models = False
        self._on_busy(self.runner.busy)

    def _models_failed(self, exc: Exception) -> None:
        self._loading_models = False
        self._on_busy(self.runner.busy)
        self.runner_error(exc)

    # --- akcje współdzielone przez zakładki ---
    def corpus_changed(self) -> None:
        """Odświeża widoki zależne od zawartości bazy."""
        self.documents_tab.refresh()
        self.search_tab.refresh_labels()
        self.ner_tab.refresh()
        self.stats_tab.refresh()

    def open_document(self, doc_id: int) -> DocumentWindow:
        return open_document_window(self.root, self.service, self.runner, doc_id)

    def show_search_with_filter(self, lemma_key: str, label: str) -> None:
        self.search_tab.set_entity_filter(lemma_key, label)
        self.notebook.select(self.search_tab)

    def runner_error(self, exc: Exception) -> None:
        messagebox.showerror("Błąd", f"{type(exc).__name__}: {exc}", parent=self.root)

    def _on_busy(self, busy: bool) -> None:
        text = "Ładowanie modeli…" if self._loading_models else ("Pracuję…" if busy else "Gotowe.")
        if self._status_note:
            text += f"   ({self._status_note})"
        self.status_var.set(text)
        try:
            self.root.configure(cursor="watch" if busy else "")
        except tk.TclError:
            pass


def build_service(fake: bool, delay: float) -> tuple[AppService, str]:
    if fake:
        from edt.fake_service import FakeService

        return FakeService(delay=delay), "tryb --fake: dane przykładowe"

    from edt.config import load_settings
    from edt.service import RealService

    return RealService(load_settings()), "baza SQLite: prawdziwe dokumenty"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="edt", description="Baza dokumentów, wyszukiwanie i NER.")
    parser.add_argument("--fake", action="store_true", help="dane przykładowe zamiast prawdziwej bazy")
    parser.add_argument("--delay", type=float, default=0.0, help="sztuczne opóźnienie FakeService (s)")
    args = parser.parse_args(argv)
    service, note = build_service(args.fake, args.delay)
    root = tk.Tk()
    MainWindow(root, service, status_note=note)
    root.mainloop()


if __name__ == "__main__":
    main()
