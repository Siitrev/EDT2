"""Okno szczegółów dokumentu: metadane, tekst z wyróżnionymi encjami, lista encji."""

from __future__ import annotations

import tkinter as tk
from collections import Counter
from tkinter import ttk

from edt.gui.runner import BackgroundRunner
from edt.gui.widgets import clear_tree, entity_color, make_readonly_text, make_tree, set_text_readonly
from edt.models import Document, NerComparison
from edt.service import AppService

SELECTED_TAG = "selected-entity"


class DocumentWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc, service: AppService, runner: BackgroundRunner, doc_id: int) -> None:
        super().__init__(parent)
        self.service = service
        self.runner = runner
        self.doc_id = doc_id
        self.document: Document | None = None
        self.title("Dokument…")
        self.geometry("1100x720")

        self.meta_var = tk.StringVar(value="Ładowanie…")
        ttk.Label(self, textvariable=self.meta_var, padding=8, justify="left").pack(fill="x")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=8)
        text_frame = ttk.Frame(paned)
        side = ttk.Frame(paned)
        paned.add(text_frame, weight=4)
        paned.add(side, weight=1)

        self.text = make_readonly_text(text_frame, height=30)
        self.text.container.pack(fill="both", expand=True)
        self.text.tag_configure(SELECTED_TAG, underline=True, relief="raised", borderwidth=1)
        self.legend = ttk.Frame(text_frame)
        self.legend.pack(fill="x", pady=(4, 0))

        ttk.Label(side, text="Encje (klik przewija do wystąpienia)").pack(anchor="w")
        self.entity_tree = make_tree(side, [("text", "Encja", 160), ("label", "Typ", 70)], height=20)
        self.entity_tree.container.pack(fill="both", expand=True)
        self.entity_tree.bind("<<TreeviewSelect>>", self._on_entity_select)
        self.hf_button = ttk.Button(side, text="Porównaj z HuggingFace NER", command=self.compare_hf)
        self.hf_button.pack(fill="x", pady=(6, 0))

        ttk.Button(self, text="Zamknij", command=self.destroy).pack(anchor="e", padx=8, pady=8)
        runner.submit(lambda: service.get_document(doc_id), self.show)

    def show(self, doc: Document) -> None:
        if not self.winfo_exists():
            return
        self.document = doc
        info = doc.info
        self.title(info.title)
        meta = [
            f"Tytuł: {info.title}",
            f"Autorzy: {info.authors or '—'}",
            f"Źródło: {info.source}{f' ({info.arxiv_id})' if info.arxiv_id else ''}   |   Typ: {info.file_type.upper()}"
            f"   |   Data: {info.published or '—'}   |   Strony: {info.n_pages or '—'}",
            f"Słowa: {info.n_words}   |   Encje: {info.n_entities}   |   Dodano: {info.added_at}",
        ]
        self.meta_var.set("\n".join(meta))

        set_text_readonly(self.text, doc.text)
        labels = sorted({e.label for e in doc.entities})
        for label in labels:
            self.text.tag_configure(label, background=entity_color(label))
        for e in doc.entities:
            self.text.tag_add(e.label, f"1.0+{e.start}c", f"1.0+{e.end}c")
        self.text.tag_raise(SELECTED_TAG)

        for w in self.legend.winfo_children():
            w.destroy()
        counts = Counter(e.label for e in doc.entities)
        for label in labels:
            tk.Label(self.legend, text=f" {label} ({counts[label]}) ", background=entity_color(label)).pack(
                side="left", padx=2
            )

        clear_tree(self.entity_tree)
        for i, e in enumerate(doc.entities):
            self.entity_tree.insert("", "end", iid=str(i), values=(e.text, e.label))

    def _on_entity_select(self, _event: tk.Event) -> None:
        sel = self.entity_tree.selection()
        if not sel or self.document is None:
            return
        e = self.document.entities[int(sel[0])]
        start, end = f"1.0+{e.start}c", f"1.0+{e.end}c"
        self.text.tag_remove(SELECTED_TAG, "1.0", "end")
        self.text.tag_add(SELECTED_TAG, start, end)
        self.text.see(start)

    def compare_hf(self) -> None:
        self.hf_button.configure(state="disabled", text="Porównuję…")

        def done(result: NerComparison) -> None:
            if self.winfo_exists():
                self.hf_button.configure(state="normal", text="Porównaj z HuggingFace NER")
                show_ner_comparison(self, result)

        def failed(exc: Exception) -> None:
            if self.winfo_exists():
                self.hf_button.configure(state="normal", text="Porównaj z HuggingFace NER")
            self.runner.show_error(exc)

        self.runner.submit(lambda: self.service.compare_ner(self.doc_id), done, failed)


def show_ner_comparison(parent: tk.Misc, r: NerComparison) -> None:
    win = tk.Toplevel(parent)
    win.title("Porównanie NER: spaCy vs HuggingFace")
    win.geometry("640x520")
    labels = sorted(set(r.spacy_counts) | set(r.hf_counts))
    lines = ["Liczba encji wg typu:", f"{'Typ':<14}{'spaCy':>8}{'HF':>8}"]
    lines += [f"{lab:<14}{r.spacy_counts.get(lab, 0):>8}{r.hf_counts.get(lab, 0):>8}" for lab in labels]
    lines += ["", f"Zgodne (ten sam zakres i typ zgrubny): {r.agreed}", ""]
    lines += [f"Tylko spaCy ({len(r.only_spacy)}):"] + [f"  {x}" for x in r.only_spacy]
    lines += ["", f"Tylko HF ({len(r.only_hf)}):"] + [f"  {x}" for x in r.only_hf]
    text = make_readonly_text(win, height=28, wrap="none")
    text.configure(font=("Consolas", 10))
    text.container.pack(fill="both", expand=True, padx=8, pady=8)
    set_text_readonly(text, "\n".join(lines))


def open_document_window(
    parent: tk.Misc, service: AppService, runner: BackgroundRunner, doc_id: int
) -> DocumentWindow:
    return DocumentWindow(parent, service, runner, doc_id)
