"""Zakładka „Encje NER”: lista encji, filtr typu, dokumenty z encją, najczęstsze encje."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from edt.gui.widgets import clear_tree, make_readonly_text, make_tree, set_text_readonly
from edt.models import EntityOccurrence, EntitySummary

if TYPE_CHECKING:
    from edt.gui.app import MainWindow

ALL_LABELS = "(wszystkie typy)"
TOP_LABELS = ["PERSON", "ORG", "GPE"]
TOP_TITLES = {"PERSON": "Osoby", "ORG": "Organizacje", "GPE": "Lokalizacje"}


class NerTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, app: MainWindow) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self._entities: dict[str, EntitySummary] = {}
        self._occurrences: dict[str, EntityOccurrence] = {}

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)
        left = ttk.Frame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=3)
        paned.add(right, weight=2)

        # --- filtr + lista encji ---
        form = ttk.Frame(left)
        form.pack(fill="x")
        ttk.Label(form, text="Typ:").pack(side="left")
        self.label_var = tk.StringVar(value=ALL_LABELS)
        self.label_combo = ttk.Combobox(form, textvariable=self.label_var, state="readonly", width=16)
        self.label_combo.pack(side="left", padx=4)
        self.label_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_entities())
        ttk.Label(form, text="Szukaj encji:").pack(side="left", padx=(8, 0))
        self.query_var = tk.StringVar()
        entry = ttk.Entry(form, textvariable=self.query_var, width=24)
        entry.pack(side="left", padx=4)
        entry.bind("<Return>", lambda _e: self.refresh_entities())
        ttk.Button(form, text="Filtruj", command=self.refresh_entities).pack(side="left")

        self.entity_tree = make_tree(
            left,
            [("text", "Encja", 220), ("label", "Typ", 80), ("mentions", "Wystąpienia", 90), ("docs", "Dokumenty", 80)],
            height=12,
        )
        self.entity_tree.container.pack(fill="both", expand=True, pady=(6, 0))
        self.entity_tree.bind("<<TreeviewSelect>>", self._on_entity_select)

        # --- dokumenty z encją ---
        docs_box = ttk.LabelFrame(left, text="Dokumenty z wybraną encją", padding=4)
        docs_box.pack(fill="both", expand=True, pady=(8, 0))
        bar = ttk.Frame(docs_box)
        bar.pack(fill="x")
        ttk.Button(bar, text="Szukaj dokumentów z tą encją", command=self.search_with_entity).pack(side="left")
        ttk.Button(bar, text="Otwórz dokument", command=self.open_selected_doc).pack(side="left", padx=6)
        self.doc_tree = make_tree(docs_box, [("title", "Dokument", 300), ("mentions", "Wystąpienia", 90)], height=6)
        self.doc_tree.container.pack(fill="both", expand=True, pady=(4, 0))
        self.doc_tree.bind("<<TreeviewSelect>>", self._on_doc_select)
        self.doc_tree.bind("<Double-1>", lambda _e: self.open_selected_doc())
        self.context = make_readonly_text(docs_box, height=5)
        self.context.container.pack(fill="x", pady=(4, 0))

        # --- najczęstsze encje ---
        top_box = ttk.LabelFrame(right, text="Najczęstsze encje", padding=4)
        top_box.pack(fill="both", expand=True)
        self.top_trees: dict[str, ttk.Treeview] = {}
        for label in TOP_LABELS:
            ttk.Label(top_box, text=TOP_TITLES[label]).pack(anchor="w", pady=(4, 0))
            tree = make_tree(top_box, [("text", "Encja", 200), ("mentions", "Wystąpienia", 90)], height=6)
            tree.container.pack(fill="both", expand=True)
            self.top_trees[label] = tree

    # --- odświeżanie ---
    def refresh(self) -> None:
        self.app.runner.submit(self.app.service.entity_labels, self._set_labels)
        self.refresh_entities()
        self.app.runner.submit(lambda: self.app.service.top_entities(TOP_LABELS, 10), self._fill_top)

    def _set_labels(self, labels: list[str]) -> None:
        self.label_combo.configure(values=[ALL_LABELS] + labels)

    def refresh_entities(self) -> None:
        label = self.label_var.get()
        label = None if label == ALL_LABELS else label
        query = self.query_var.get().strip() or None
        self.app.runner.submit(lambda: self.app.service.list_entities(label, query), self._fill_entities)

    def _fill_entities(self, items: list[EntitySummary]) -> None:
        clear_tree(self.entity_tree)
        self._entities.clear()
        for i, e in enumerate(items):
            iid = f"e{i}"
            self._entities[iid] = e
            self.entity_tree.insert("", "end", iid=iid, values=(e.display_text, e.label, e.n_mentions, e.n_docs))

    def _fill_top(self, top: dict[str, list[EntitySummary]]) -> None:
        for label, tree in self.top_trees.items():
            clear_tree(tree)
            for e in top.get(label, []):
                tree.insert("", "end", values=(e.display_text, e.n_mentions))

    # --- zdarzenia ---
    def _selected_entity(self) -> EntitySummary | None:
        sel = self.entity_tree.selection()
        return self._entities.get(sel[0]) if sel else None

    def _on_entity_select(self, _event: tk.Event) -> None:
        e = self._selected_entity()
        if e is None:
            return
        self.app.runner.submit(
            lambda: self.app.service.documents_with_entity(e.lemma_key, e.label), self._fill_docs
        )

    def _fill_docs(self, occurrences: list[EntityOccurrence]) -> None:
        clear_tree(self.doc_tree)
        self._occurrences.clear()
        set_text_readonly(self.context, "")
        for o in occurrences:
            iid = str(o.doc_id)
            self._occurrences[iid] = o
            self.doc_tree.insert("", "end", iid=iid, values=(o.title, o.n_mentions))

    def _on_doc_select(self, _event: tk.Event) -> None:
        sel = self.doc_tree.selection()
        if sel and sel[0] in self._occurrences:
            snippets = self._occurrences[sel[0]].snippets
            set_text_readonly(self.context, "\n\n".join(f"…{s}…" for s in snippets))

    def open_selected_doc(self) -> None:
        sel = self.doc_tree.selection()
        if sel:
            self.app.open_document(int(sel[0]))

    def search_with_entity(self) -> None:
        e = self._selected_entity()
        if e is not None:
            self.app.show_search_with_filter(e.lemma_key, e.label)
