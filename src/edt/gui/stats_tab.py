"""Zakładka „Statystyki”: liczby korpusu i wykresy matplotlib."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from edt.models import CorpusStats

if TYPE_CHECKING:
    from edt.gui.app import MainWindow


class StatsTab(ttk.Frame):
    def __init__(self, parent: tk.Misc, app: MainWindow) -> None:
        super().__init__(parent, padding=8)
        self.app = app

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.summary_var = tk.StringVar(value="—")
        ttk.Label(bar, textvariable=self.summary_var).pack(side="left")
        ttk.Button(bar, text="Odśwież", command=self.refresh).pack(side="right")
        self.figure = Figure(figsize=(10, 6), dpi=90, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))

    def refresh(self) -> None:
        self.app.runner.submit(self.app.service.stats, self.show)

    def show(self, s: CorpusStats) -> None:
        fig = self.figure
        fig.clear()
        if s.n_docs == 0:
            self.summary_var.set("Brak danych — dodaj dokumenty TXT/PDF lub zaimportuj je z arXiv.")
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "Brak danych", ha="center", va="center", fontsize=14)
            ax.set_axis_off()
            self.canvas.draw_idle()
            return

        sources = ", ".join(f"{k}: {v}" for k, v in sorted(s.source_counts.items())) or "—"
        self.summary_var.set(
            f"Dokumenty: {s.n_docs}   |   Słowa łącznie: {s.n_words_total}   |   "
            f"Długość (słowa) min/śr/max: {s.words_min} / {s.words_mean:.0f} / {s.words_max}   |   "
            f"Źródła: {sources}"
        )
        grid = fig.add_gridspec(2, 2)
        ax_len = fig.add_subplot(grid[0, 0])
        ax_len.hist(s.doc_lengths, bins=min(20, max(5, s.n_docs)), color="#4c78a8")
        ax_len.set_title("Długość dokumentów")
        ax_len.set_xlabel("liczba słów")
        ax_len.set_ylabel("dokumenty")
        ax_lab = fig.add_subplot(grid[1, 0])
        labels = sorted(s.label_counts.items(), key=lambda kv: kv[1])
        ax_lab.barh([k for k, _ in labels], [v for _, v in labels], color="#f58518")
        ax_lab.set_title("Rozkład typów encji")
        ax_lab.set_xlabel("wystąpienia")
        ax_terms = fig.add_subplot(grid[:, 1])
        terms = list(reversed(s.top_terms[:20]))
        ax_terms.barh([t for t, _ in terms], [c for _, c in terms], color="#54a24b")
        ax_terms.set_title("Najczęstsze terminy (lematy)")
        ax_terms.set_xlabel("wystąpienia")
        self.canvas.draw_idle()
