"""Zakładka „Wyszukiwarka”: porównanie trzech metod obok siebie dla jednego zapytania."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from edt.gui.widgets import clear_tree, make_readonly_text, make_tree, set_text_readonly
from edt.models import (
    METHOD_LABELS,
    METHOD_PAIRS,
    ComparisonResult,
    EntityFilter,
    SearchHit,
    SearchMethod,
)

if TYPE_CHECKING:
    from edt.gui.app import MainWindow

ALL_LABELS = "(dowolny typ)"
SHORT = {SearchMethod.KEYWORD: "KW", SearchMethod.TFIDF: "TF", SearchMethod.SEMANTIC: "SEM"}


def format_score(method: SearchMethod, score: float) -> str:
    return str(int(score)) if method is SearchMethod.KEYWORD else f"{score:.3f}"


def rank_delta(a: int | None, b: int | None) -> str:
    """Różnica pozycji a−b; '—', gdy dokumentu brak w którejś liście."""
    if a is None or b is None:
        return "—"
    return f"{a - b:+d}" if a != b else "0"


class SearchTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, app: MainWindow) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self._hits: dict[str, SearchHit] = {}

        # --- panel zapytania ---
        form = ttk.Frame(self)
        form.pack(fill="x")
        ttk.Label(form, text="Zapytanie:").grid(row=0, column=0, sticky="w")
        self.query_var = tk.StringVar()
        query_entry = ttk.Entry(form, textvariable=self.query_var, width=60)
        query_entry.grid(row=0, column=1, columnspan=3, sticky="we", padx=4)
        query_entry.bind("<Return>", lambda _e: self.run_search())
        self.search_button = ttk.Button(form, text="Szukaj", command=self.run_search)
        self.search_button.grid(row=0, column=4, padx=4)

        ttk.Label(form, text="Top-k:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        options = ttk.Frame(form)
        options.grid(row=1, column=1, sticky="w", padx=4, pady=(6, 0))
        self.topk_var = tk.IntVar(value=10)
        ttk.Spinbox(options, from_=5, to=50, textvariable=self.topk_var, width=5).pack(side="left")
        self.lemma_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Dopasowanie po lematach (słowa kluczowe)", variable=self.lemma_var).pack(
            side="left", padx=(16, 0)
        )

        ttk.Label(form, text="Filtr encji:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.label_var = tk.StringVar(value=ALL_LABELS)
        filters = ttk.Frame(form)
        filters.grid(row=2, column=1, columnspan=4, sticky="w", padx=4, pady=(6, 0))
        self.label_combo = ttk.Combobox(filters, textvariable=self.label_var, state="readonly", width=24)
        self.label_combo.pack(side="left")
        ttk.Label(filters, text="Encja (lemat):").pack(side="left", padx=(16, 4))
        self.entity_var = tk.StringVar()
        ttk.Entry(filters, textvariable=self.entity_var, width=28).pack(side="left")
        ttk.Button(filters, text="Wyczyść filtr", command=self.clear_filter).pack(side="left", padx=(8, 0))
        form.columnconfigure(1, weight=1)

        # --- wyniki: trzy listy obok siebie ---
        lists = ttk.Frame(self)
        lists.pack(fill="both", expand=True, pady=(8, 0))
        self.method_trees: dict[SearchMethod, ttk.Treeview] = {}
        for col, method in enumerate(SearchMethod):
            box = ttk.LabelFrame(lists, text=METHOD_LABELS[method], padding=4)
            box.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 4, 0))
            tree = make_tree(box, [("title", "Dokument", 220), ("rank", "#", 36), ("score", "Wynik", 64)], height=10)
            tree.container.pack(fill="both", expand=True)
            tree.bind("<<TreeviewSelect>>", self._on_select)
            tree.bind("<Double-1>", self._on_open)
            self.method_trees[method] = tree
            lists.columnconfigure(col, weight=1)
        lists.rowconfigure(0, weight=1)

        # --- tabela porównawcza + metryki ---
        cmp_box = ttk.LabelFrame(self, text="Porównanie rankingów", padding=4)
        cmp_box.pack(fill="both", expand=True, pady=(8, 0))
        columns = [("title", "Dokument", 300)]
        columns += [(m.value, SHORT[m], 50) for m in SearchMethod]
        columns += [(f"{a.value}-{b.value}", f"Δ {SHORT[a]}–{SHORT[b]}", 80) for a, b in METHOD_PAIRS]
        self.compare_tree = make_tree(cmp_box, columns, height=7)
        self.compare_tree.container.pack(fill="both", expand=True)
        self.compare_tree.bind("<Double-1>", self._on_open)
        self.metrics_var = tk.StringVar()
        ttk.Label(cmp_box, textvariable=self.metrics_var).pack(anchor="w", pady=(4, 0))

        # --- fragment tekstu ---
        snip_box = ttk.LabelFrame(self, text="Fragment (zaznacz wynik; dwuklik otwiera dokument)", padding=4)
        snip_box.pack(fill="x", pady=(8, 0))
        self.snippet = make_readonly_text(snip_box, height=4)
        self.snippet.container.pack(fill="x")

    # --- filtr encji ---
    def set_labels(self, labels: list[str]) -> None:
        self.label_combo.configure(values=[ALL_LABELS] + labels)

    def refresh_labels(self) -> None:
        self.app.runner.submit(self.app.service.entity_labels, self.set_labels)

    def set_entity_filter(self, lemma_key: str | None, label: str | None) -> None:
        self.entity_var.set(lemma_key or "")
        self.label_var.set(label or ALL_LABELS)

    def clear_filter(self) -> None:
        self.set_entity_filter(None, None)

    def current_filter(self) -> EntityFilter | None:
        label = self.label_var.get()
        f = EntityFilter(
            lemma_key=self.entity_var.get().strip().lower() or None,
            label=None if label == ALL_LABELS else label or None,
        )
        return None if f.is_empty else f

    # --- wyszukiwanie ---
    def run_search(self) -> None:
        """Zawsze porównanie trzech metod dla tego samego zapytania."""
        query = self.query_var.get().strip()
        if not query:
            return
        try:
            top_k = max(1, int(self.topk_var.get()))
        except (tk.TclError, ValueError):
            top_k = 10
        flt = self.current_filter()
        lemma = bool(self.lemma_var.get())
        service = self.app.service
        self.search_button.configure(state="disabled")
        self._clear_results()

        def failed(exc: Exception) -> None:
            self.search_button.configure(state="normal")
            self.app.runner_error(exc)

        self.app.runner.submit(lambda: service.compare(query, top_k, flt, lemma), self._show_comparison, failed)

    def _clear_results(self) -> None:
        for tree in self.method_trees.values():
            clear_tree(tree)
        clear_tree(self.compare_tree)
        self._hits.clear()
        self.metrics_var.set("")
        set_text_readonly(self.snippet, "")

    def _fill_method(self, method: SearchMethod, hits: list[SearchHit]) -> None:
        tree = self.method_trees[method]
        for h in hits:
            iid = f"{method.value}:{h.doc_id}"
            self._hits[iid] = h
            tree.insert("", "end", iid=iid, values=(h.title, h.rank, format_score(method, h.score)))
        if not hits:
            tree.insert("", "end", values=("(brak wyników)", "", ""))

    def _show_comparison(self, result: ComparisonResult) -> None:
        self.search_button.configure(state="normal")
        for method, hits in result.hits.items():
            self._fill_method(method, hits)
        for row in result.rows:
            ranks = [row.ranks.get(m) for m in SearchMethod]
            deltas = [rank_delta(row.ranks.get(a), row.ranks.get(b)) for a, b in METHOD_PAIRS]
            self.compare_tree.insert(
                "",
                "end",
                iid=f"cmp:{row.doc_id}",
                values=(row.title, *[r if r is not None else "—" for r in ranks], *deltas),
            )
        parts = [
            f"{SHORT[a]}–{SHORT[b]}: wspólne {result.overlap[(a, b)]}/{result.top_k}, "
            f"Jaccard {result.jaccard[(a, b)]:.2f}"
            for a, b in METHOD_PAIRS
        ]
        self.metrics_var.set(f"Top-{result.top_k}:   " + "   |   ".join(parts))

    # --- zdarzenia list ---
    def _doc_id_from_iid(self, iid: str) -> int | None:
        try:
            return int(iid.split(":", 1)[1])
        except (IndexError, ValueError):
            return None

    def _on_select(self, event: tk.Event) -> None:
        tree: ttk.Treeview = event.widget
        sel = tree.selection()
        if sel and sel[0] in self._hits:
            set_text_readonly(self.snippet, self._hits[sel[0]].snippet)

    def _on_open(self, event: tk.Event) -> None:
        tree: ttk.Treeview = event.widget
        iid = tree.focus()
        doc_id = self._doc_id_from_iid(iid) if iid else None
        if doc_id is not None:
            self.app.open_document(doc_id)
