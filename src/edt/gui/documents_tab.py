"""Zakładka „Baza dokumentów”: lista, dodawanie (pliki, arXiv), usuwanie, otwieranie."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING

from edt.gui.dialogs import ArxivDialog, ProgressDialog, show_add_report
from edt.gui.widgets import clear_tree, make_tree
from edt.models import AddReport, DocumentInfo

if TYPE_CHECKING:
    from edt.gui.app import MainWindow

SOURCE_LABELS = {"arxiv": "arXiv", "upload": "plik"}


class DocumentsTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, app: MainWindow) -> None:
        super().__init__(parent, padding=8)
        self.app = app

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        self.buttons = [
            ttk.Button(bar, text="Dodaj pliki…", command=self.add_files),
            ttk.Button(bar, text="Pobierz z arXiv…", command=self.import_arxiv),
            ttk.Button(bar, text="Otwórz", command=self.open_selected),
            ttk.Button(bar, text="Usuń", command=self.delete_selected),
            ttk.Button(bar, text="Odśwież", command=self.refresh),
        ]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 6))
        self.count_var = tk.StringVar()
        ttk.Label(bar, textvariable=self.count_var).pack(side="right")

        self.tree = make_tree(
            self,
            [
                ("title", "Tytuł", 380),
                ("source", "Źródło", 70),
                ("type", "Typ", 50),
                ("authors", "Autorzy", 220),
                ("published", "Data", 90),
                ("words", "Słowa", 70),
                ("entities", "Encje", 60),
            ],
            height=20,
        )
        self.tree.container.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", lambda _e: self.open_selected())
        self.tree.bind("<Delete>", lambda _e: self.delete_selected())

    # --- akcje ---
    def refresh(self) -> None:
        self.app.runner.submit(self.app.service.list_documents, self._fill)

    def _fill(self, docs: list[DocumentInfo]) -> None:
        clear_tree(self.tree)
        for d in docs:
            self.tree.insert(
                "",
                "end",
                iid=str(d.id),
                values=(
                    d.title,
                    SOURCE_LABELS.get(d.source, d.source),
                    d.file_type.upper(),
                    d.authors,
                    d.published or "",
                    d.n_words,
                    d.n_entities,
                ),
            )
        self.count_var.set(f"Dokumentów: {len(docs)}")

    def _selected_ids(self) -> list[int]:
        return [int(i) for i in self.tree.selection()]

    def open_selected(self) -> None:
        for doc_id in self._selected_ids()[:5]:
            self.app.open_document(doc_id)

    def delete_selected(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        if not messagebox.askyesno("Usuń", f"Usunąć zaznaczone dokumenty ({len(ids)})?", parent=self):
            return

        def work() -> None:
            for doc_id in ids:
                self.app.service.delete_document(doc_id)

        self.app.runner.submit(work, lambda _r: self.app.corpus_changed())

    def add_files(self) -> None:
        names = filedialog.askopenfilenames(
            parent=self,
            title="Wybierz dokumenty",
            filetypes=[("Dokumenty", "*.pdf *.txt"), ("PDF", "*.pdf"), ("Tekst", "*.txt")],
        )
        if names:
            paths = [Path(n) for n in names]
            self._run_import("Dodawanie dokumentów", lambda progress: self.app.service.add_files(paths, progress))

    def import_arxiv(self) -> None:
        result = ArxivDialog(self).show()
        if result:
            query, count = result
            self._run_import(
                "Pobieranie z arXiv",
                lambda progress: self.app.service.import_arxiv(query, count, progress),
            )

    def _run_import(self, title: str, work) -> None:  # noqa: ANN001 - work(progress) -> AddReport
        dialog = ProgressDialog(self, title)
        progress = self.app.runner.tk_callback(dialog.update_progress)
        self._set_buttons("disabled")

        def done(report: AddReport) -> None:
            dialog.close()
            self._set_buttons("normal")
            show_add_report(self, report)
            self.app.corpus_changed()

        def failed(exc: Exception) -> None:
            dialog.close()
            self._set_buttons("normal")
            messagebox.showerror(title, f"{type(exc).__name__}: {exc}", parent=self)

        self.app.runner.submit(lambda: work(progress), done, failed)

    def _set_buttons(self, state: str) -> None:
        for b in self.buttons:
            b.configure(state=state)
