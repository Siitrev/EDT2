"""Drobne pomocnicze widżety i stałe wspólne dla zakładek."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

# Kolory wyróżnień encji (typy spaCy + zgrubne typy HF).
ENTITY_COLORS: dict[str, str] = {
    "PERSON": "#ffd6a5",
    "PER": "#ffd6a5",
    "ORG": "#bde0fe",
    "GPE": "#caffbf",
    "LOC": "#caffbf",
    "FAC": "#d0f4de",
    "NORP": "#e4c1f9",
    "DATE": "#fdffb6",
    "TIME": "#fdffb6",
    "MONEY": "#ffc6ff",
    "PERCENT": "#ffc6ff",
    "CARDINAL": "#e9ecef",
    "ORDINAL": "#e9ecef",
    "QUANTITY": "#e9ecef",
    "PRODUCT": "#a0c4ff",
    "EVENT": "#ffadad",
    "WORK_OF_ART": "#ffadad",
    "LAW": "#cdb4db",
    "LANGUAGE": "#cdb4db",
    "MISC": "#dee2e6",
}
DEFAULT_ENTITY_COLOR = "#dee2e6"


def entity_color(label: str) -> str:
    return ENTITY_COLORS.get(label, DEFAULT_ENTITY_COLOR)


def make_tree(
    parent: tk.Misc,
    columns: list[tuple[str, str, int]],
    height: int = 10,
    stretch_first: bool = True,
) -> ttk.Treeview:
    """Treeview z paskiem przewijania w ramce. `columns`: (id, nagłówek, szerokość)."""
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings", height=height)
    for i, (cid, heading, width) in enumerate(columns):
        tree.heading(cid, text=heading)
        tree.column(cid, width=width, stretch=(i == 0 and stretch_first), anchor="w" if i == 0 else "center")
    sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    tree.container = frame  # type: ignore[attr-defined]
    return tree


def clear_tree(tree: ttk.Treeview) -> None:
    tree.delete(*tree.get_children())


def make_readonly_text(parent: tk.Misc, height: int = 6, wrap: str = "word") -> tk.Text:
    """Text z paskiem przewijania; `set_text_readonly` ustawia treść."""
    frame = ttk.Frame(parent)
    text = tk.Text(frame, height=height, wrap=wrap, state="disabled", padx=6, pady=4, font=("Segoe UI", 10))
    sb = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=sb.set)
    text.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    text.container = frame  # type: ignore[attr-defined]
    return text


def set_text_readonly(text: tk.Text, content: str) -> None:
    text.configure(state="normal")
    text.delete("1.0", "end")
    text.insert("1.0", content)
    text.configure(state="disabled")
