"""Shared helpers for the experiment regression tests.

The tests check that the experiment code still reproduces what it produced when the paper's results were made:
frozen files keep their registered hashes and pass their self-tests, and analyses re-run on stored data print the
stored reports. They need only the standard library and pytest (plus numpy for a few analyses, and torch for the E2
self-tests, which are skipped without it).

Run from the repository root:

    python -m pytest experiments/tests

Some stored data are not in git (the final S4 copies, the revision copies, S1's per-token score files). Point
QURL_DATA_ROOT at an `experiments/` folder that has them; tests whose data are missing are skipped, and say so.
"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]                     # experiments/
REPO = EXP.parent
DATA = Path(os.environ.get("QURL_DATA_ROOT", EXP)).resolve()   # experiments/ folder holding the untracked data
PY = sys.executable

# Lines that name a machine-specific path differ between the server that wrote a report and the machine re-running
# it; they are left out of the comparison. Everything else must match exactly.
PATH_LINE = re.compile(r"(/localhome/|/home/|/root/|[A-Za-z]:[\\/]|~/|" + re.escape(str(DATA)) + r")")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_available(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


def run_python(args, cwd=REPO, timeout=3600, isolated=True) -> str:
    """Run a script with this interpreter and return its stdout; fail with its stderr if it fails."""
    cmd = [PY, "-I", *map(str, args)] if isolated else [PY, *map(str, args)]
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        pytest.fail(f"{' '.join(cmd)} exited with {proc.returncode}:\n{proc.stderr[-4000:]}")
    return proc.stdout


def report_lines(text: str) -> list[str]:
    """A report's lines without line-ending differences, trailing blanks or machine-specific path lines."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")
    return [line.rstrip() for line in lines if not PATH_LINE.search(line)]


def need(*paths: Path) -> None:
    """Skip the test if stored data it needs are absent (see QURL_DATA_ROOT)."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip("stored data not available (set QURL_DATA_ROOT): " + ", ".join(missing))


def assert_same_report(got: str, expected_file: Path) -> None:
    exp_lines = report_lines(Path(expected_file).read_text(encoding="utf-8", errors="replace"))
    got_lines = report_lines(got)
    if got_lines != exp_lines:
        import difflib

        diff = "\n".join(list(difflib.unified_diff(exp_lines, got_lines, "stored", "re-run", lineterm=""))[:80])
        pytest.fail(f"re-run differs from {expected_file}:\n{diff}")
