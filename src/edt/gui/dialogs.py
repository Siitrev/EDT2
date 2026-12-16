"""Okna dialogowe: pobieranie z arXiv i postęp operacji."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from edt.models import AddReport


class ArxivDialog(tk.Toplevel):
    """Modalne okno: zapytanie + liczba wyników. Wynik w `self.result` albo None."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("Pobierz z arXiv")
        self.resizable(False, False)
        self.result: tuple[str, int] | None = None
        self.query_var = tk.StringVar()
        self.count_var = tk.IntVar(value=20)

        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Zapytanie (np. retrieval augmented generation):").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(body, textvariable=self.query_var, width=50)
        entry.grid(row=1, column=0, columnspan=2, sticky="we", pady=(2, 8))
        ttk.Label(body, text="Liczba artykułów (1–100):").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(body, from_=1, to=100, textvariable=self.count_var, width=6).grid(row=2, column=1, sticky="e")
        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text="Pobierz", command=self._ok).pack(side="right", padx=(0, 6))

        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self.destroy())
        self.transient(parent)
        entry.focus_set()

    def _ok(self) -> None:
        query = self.query_var.get().strip()
        try:
            count = int(self.count_var.get())
        except (tk.TclError, ValueError):
            count = 0
        if not query:
            messagebox.showwarning("arXiv", "Podaj zapytanie.", parent=self)
            return
        if not 1 <= count <= 100:
            messagebox.showwarning("arXiv", "Liczba artykułów musi być w zakresie 1–100.", parent=self)
            return
        self.result = (query, count)
        self.destroy()

    def show(self) -> tuple[str, int] | None:
        self.grab_set()
        self.wait_window()
        return self.result


class ProgressDialog(tk.Toplevel):
    """Okno postępu. `update_progress` wołać w wątku Tk (np. przez `runner.tk_callback`)."""

    def __init__(self, parent: tk.Misc, title: str) -> None:
        super().__init__(parent)
        self.title(title)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", lambda: None)  # zamykane przez kod po zakończeniu
        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        self.message_var = tk.StringVar(value="Start…")
        ttk.Label(body, textvariable=self.message_var, width=60).pack(anchor="w")
        self.bar = ttk.Progressbar(body, mode="indeterminate", length=380)
        self.bar.pack(fill="x", pady=(8, 0))
        self.bar.start(12)
        self.transient(parent)

    def update_progress(self, done: int, total: int, message: str) -> None:
        if not self.winfo_exists():
            return
        if self.bar.cget("mode") != "determinate":
            self.bar.stop()
            self.bar.configure(mode="determinate")
        self.bar.configure(maximum=max(total, 1), value=done)
        self.message_var.set(f"{done}/{total}: {message}")

    def close(self) -> None:
        if self.winfo_exists():
            self.destroy()


def show_add_report(parent: tk.Misc, report: AddReport) -> None:
    lines = [f"Dodano: {len(report.added)}"]
    if report.skipped:
        lines.append(f"Pominięto (już w bazie): {len(report.skipped)}")
        lines += [f"  • {name}" for name in report.skipped[:10]]
    if report.errors:
        lines.append(f"Błędy: {len(report.errors)}")
        lines += [f"  • {name}: {msg}" for name, msg in report.errors[:10]]
    show = messagebox.showwarning if report.errors else messagebox.showinfo
    show("Podsumowanie", "\n".join(lines), parent=parent)
