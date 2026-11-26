"""The as-run experiment code: the exact files that produced the paper's results, for equivalence tests.

The experiment code was consolidated into this package after the runs. The tag as-run-2026-11-25 records the code as
it ran, and every consolidated piece is tested against it bit for bit. A file is read from QURL_AS_RUN_DIR, a
directory holding the tagged tree (`git archive as-run-2026-11-25 | tar -x -C <dir>`); else from the folder `as_run/`
next to `qurl/`, which the code release ships in place of git history; else with `git show <tag>:<path>`.

A missing original fails the test that needs it: an equivalence test that silently skips would prove nothing.
Deselect them explicitly with `-m "not as_run"` where the as-run code cannot be had.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

TAG = "as-run-2026-11-25"
REPO = Path(__file__).resolve().parents[2]


def _root() -> Path | None:
    """The directory holding the as-run tree, or None to read it from git."""
    env = os.environ.get("QURL_AS_RUN_DIR")
    if env:
        return Path(env)
    bundled = REPO / "as_run"
    return bundled if bundled.is_dir() else None


def _file(root: Path, path: str) -> Path:
    p = root / path
    if not p.is_file():
        pytest.fail(f"as-run file {path} not in {root}")
    return p


def read(path: str) -> str:
    """Source text of `path` (from the repository root) as it ran."""
    root = _root()
    if root is not None:
        return _file(root, path).read_text(encoding="utf-8")
    try:
        out = subprocess.run(["git", "show", f"{TAG}:{path}"], cwd=REPO, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.fail(f"cannot read as-run file {TAG}:{path} ({e}); set QURL_AS_RUN_DIR or deselect -m 'not as_run'")
    return out.stdout.decode("utf-8")


def read_bytes(path: str) -> bytes:
    root = _root()
    if root is not None:
        return _file(root, path).read_bytes()
    try:
        return subprocess.run(["git", "show", f"{TAG}:{path}"], cwd=REPO, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.fail(f"cannot read as-run file {TAG}:{path} ({e})")


def load(path: str, name: str, extra_globals: dict | None = None) -> types.ModuleType:
    """Execute an as-run source file as a fresh module `name` (not registered in sys.modules)."""
    module = types.ModuleType(name)
    module.__file__ = str(REPO / path)
    if extra_globals:
        module.__dict__.update(extra_globals)
    exec(compile(read(path), f"{TAG}:{path}", "exec"), module.__dict__)
    return module


def stub_modules(monkeypatch, modules: dict[str, dict]) -> None:
    """Register stub modules (dotted name -> attributes) in sys.modules, each attached to its parent."""
    for name, attrs in modules.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    for name in modules:
        parent, _, leaf = name.rpartition(".")
        if parent in modules:
            setattr(sys.modules[parent], leaf, sys.modules[name])
