import time
import tkinter as tk
from tkinter import ttk

import pytest

from edt.fake_service import FakeService
from edt.gui.app import MainWindow
from edt.gui.document_window import open_document_window
from edt.gui.runner import BackgroundRunner


@pytest.fixture
def tk_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


def _pump(root, done, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end and not done():
        root.update()
        time.sleep(0.02)


def test_main_window_builds_with_fake(tk_root):
    w = MainWindow(tk_root, FakeService())
    tk_root.update()
    assert len(w.notebook.tabs()) == 4


def test_main_window_loads_documents_list(tk_root):
    s = FakeService()
    w = MainWindow(tk_root, s)
    tree = w.documents_tab.tree
    _pump(tk_root, lambda: len(tree.get_children()) > 0)
    assert len(tree.get_children()) == len(s.list_documents())


def test_compare_fills_three_lists_and_table(tk_root):
    w = MainWindow(tk_root, FakeService())
    tab = w.search_tab
    tab.query_var.set("neural network")
    tab.run_search()
    _pump(tk_root, lambda: len(tab.compare_tree.get_children()) > 0)
    assert all(len(t.get_children()) > 0 for t in tab.method_trees.values())
    assert len(tab.compare_tree.get_children()) > 0


def test_search_tab_has_only_comparison_mode(tk_root):
    w = MainWindow(tk_root, FakeService())
    tab = w.search_tab
    assert not hasattr(tab, "mode_var")
    labels = [c.cget("text") for c in tab.winfo_children()[0].winfo_children() if isinstance(c, ttk.Label)]
    assert "Tryb:" not in labels


def test_runner_delivers_result_on_tk_thread(tk_root):
    got = []
    r = BackgroundRunner(tk_root)
    r.submit(lambda: 42, got.append)
    _pump(tk_root, lambda: got)
    assert got == [42]


def test_runner_reports_error(tk_root):
    errs = []
    r = BackgroundRunner(tk_root)
    r.submit(lambda: 1 / 0, lambda _: None, errs.append)
    _pump(tk_root, lambda: errs)
    assert isinstance(errs[0], ZeroDivisionError)


def test_document_window_tags_entities(tk_root):
    s = FakeService()
    doc_id = s.list_documents()[0].id
    win = open_document_window(tk_root, s, BackgroundRunner(tk_root), doc_id)
    label = s.get_document(doc_id).entities[0].label
    _pump(tk_root, lambda: win.text.tag_ranges(label))
    assert win.text.tag_ranges(label)
