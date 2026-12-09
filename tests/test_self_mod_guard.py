import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELFMOD = os.path.join(ROOT, "live_panels", "self_modifier.py")


def load_mod():
    spec = importlib.util.spec_from_file_location("self_modifier_under_test", SELFMOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_guard_blocks_outside_project(monkeypatch):
    monkeypatch.delenv("LIBRARY_ALLOW_OUTSIDE_PROJECT", raising=False)
    mod = load_mod()
    err = mod._guard_path("/tmp/definite_outside.txt", "write")
    assert err and "guard" in err["error"]


def test_guard_allows_inside_project(monkeypatch):
    monkeypatch.delenv("LIBRARY_ALLOW_OUTSIDE_PROJECT", raising=False)
    mod = load_mod()
    assert mod._guard_path(os.path.join(mod.PROJECT_DIR, "memory.py"), "write") is None


def test_guard_opt_out(monkeypatch):
    monkeypatch.setenv("LIBRARY_ALLOW_OUTSIDE_PROJECT", "1")
    mod = load_mod()
    assert mod._guard_path("/tmp/definite_outside.txt", "write") is None