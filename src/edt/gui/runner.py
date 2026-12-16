"""Wykonywanie ciężkich operacji poza wątkiem Tk.

Jeden wątek roboczy (modele NLP nie muszą być bezpieczne wielowątkowo). Wyniki
i błędy wracają do wątku Tk przez kolejkę odpytywaną `root.after`.
"""

from __future__ import annotations

import queue
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class BackgroundRunner:
    def __init__(self, root: tk.Misc, poll_ms: int = 100) -> None:
        self._root = root
        self._poll_ms = poll_ms
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edt-worker")
        self._queue: queue.Queue[tuple[Callable[..., Any], tuple[Any, ...]]] = queue.Queue()
        self._pending = 0
        self._busy_listeners: list[Callable[[bool], None]] = []
        self._after_id: str | None = None
        self._closed = False
        root.bind("<Destroy>", self._on_destroy, add="+")
        self._poll()

    # --- API ---
    def submit(
        self,
        fn: Callable[[], T],
        on_done: Callable[[T], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Uruchamia `fn` w wątku roboczym; `on_done`/`on_error` wołane w wątku Tk."""
        handler = on_error or self.show_error
        self._pending += 1
        self._notify_busy()

        def job() -> None:
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 - błąd przekazywany do GUI
                self._queue.put((self._finish, (handler, exc)))
            else:
                self._queue.put((self._finish, (on_done, result)))

        self._executor.submit(job)

    def tk_callback(self, fn: Callable[..., None]) -> Callable[..., None]:
        """Opakowuje `fn` tak, by wywołanie z dowolnego wątku wykonało się w wątku Tk."""

        def wrapper(*args: Any) -> None:
            self._queue.put((fn, args))

        return wrapper

    @property
    def busy(self) -> bool:
        return self._pending > 0

    def add_busy_listener(self, fn: Callable[[bool], None]) -> None:
        self._busy_listeners.append(fn)

    def close(self) -> None:
        self._closed = True
        if self._after_id is not None:
            try:
                self._root.after_cancel(self._after_id)
            except tk.TclError:
                pass
        self._executor.shutdown(wait=False, cancel_futures=True)

    # --- wnętrze ---
    def _finish(self, callback: Callable[[Any], None], value: Any) -> None:
        self._pending -= 1
        self._notify_busy()
        callback(value)

    def _notify_busy(self) -> None:
        for fn in self._busy_listeners:
            fn(self.busy)

    def _poll(self) -> None:
        if self._closed:
            return
        while True:
            try:
                fn, args = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - błąd w callbacku GUI nie może zatrzymać pętli
                self.show_error(exc)
        try:
            self._after_id = self._root.after(self._poll_ms, self._poll)
        except tk.TclError:
            self._closed = True

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self._root:
            self.close()

    def show_error(self, exc: Exception) -> None:
        try:
            messagebox.showerror("Błąd", f"{type(exc).__name__}: {exc}", parent=self._root)
        except tk.TclError:
            pass
