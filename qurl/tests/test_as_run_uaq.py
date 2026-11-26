"""qurl.uaq against the two other as-run UAQ scripts (S4's is compared in test_uaq.py), on tiny checkpoints.

  - S3's make_uaq_checkpoint.py (arms R2 and R4 of S3, E2 and the revision runs): the FP32 checkpoint's files are
    byte-identical, except uaq.json, which now records S4's exact s = 2 probe in place of S3's fixed tolerance.
  - S1's e0/make_uaq_checkpoints.py (S1, X6, X7, QKV): the checkpoints stored in the source dtype (BF16) are
    byte-identical, and so are the JSON lines it prints, for the library function and for the new e0 wrapper.
"""
from __future__ import annotations

import io
import json
import os
import runpy
import sys
from contextlib import redirect_stdout

import pytest

import as_run
from qurl import uaq
from qurl_test_support import write_tiny_checkpoint

pytestmark = pytest.mark.as_run


def files(root):
    return {str(p.relative_to(root)).replace("\\", "/"): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_fp32_matches_s3(tmp_path, monkeypatch):
    src, ours, theirs = tmp_path / "src", tmp_path / "ours", tmp_path / "theirs"
    write_tiny_checkpoint(src, seed=4)
    uaq.main(["--model", str(src), "--s", "1.5", "--out", str(ours)])
    original = as_run.load("experiments/s3/make_uaq_checkpoint.py", "s3_make_uaq_checkpoint")
    monkeypatch.setattr(sys, "argv", ["make_uaq_checkpoint.py", "--model", str(src), "--s", "1.5",
                                      "--out", str(theirs)])
    original.main()
    a, b = files(ours), files(theirs)
    assert sorted(a) == sorted(b) and "model.safetensors" in a
    for name in a:
        if name != "uaq.json":
            assert a[name] == b[name], name


@pytest.fixture
def local_hub(tmp_path, monkeypatch):
    """A tiny BF16 checkpoint that huggingface_hub.snapshot_download returns for any model id."""
    import huggingface_hub

    src = tmp_path / "hub_snapshot"
    write_tiny_checkpoint(src, seed=6)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda model_id, *a, **k: str(src))
    return src


def run_capture(fn):
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn()
    return buf.getvalue()


@pytest.mark.parametrize("scales", [[1.5, 2.0], [1.45]])
def test_source_storage_matches_e0(tmp_path, local_hub, monkeypatch, scales):
    ours_root, theirs_root, wrap_root = tmp_path / "ours", tmp_path / "theirs", tmp_path / "wrapper"
    out_ours = run_capture(lambda: uaq.make_source_checkpoints("Qwen/any", str(ours_root), scales))

    original = as_run.load("experiments/e0/make_uaq_checkpoints.py", "e0_make_uaq_checkpoints")
    monkeypatch.setattr(sys, "argv", ["make_uaq_checkpoints.py", "Qwen/any", str(theirs_root), *map(str, scales)])
    out_theirs = run_capture(original.main)

    wrapper = str(as_run.REPO / "experiments/e0/make_uaq_checkpoints.py")
    monkeypatch.setattr(sys, "argv", ["make_uaq_checkpoints.py", "Qwen/any", str(wrap_root), *map(str, scales)])
    out_wrap = run_capture(lambda: runpy.run_path(wrapper, run_name="__main__"))

    assert files(ours_root) == files(theirs_root) == files(wrap_root)
    assert len(files(ours_root)) > 2 * len(scales)

    def records(out, root):   # the printed JSON lines, with each output directory relative to its root
        recs = [json.loads(line) for line in out.splitlines()]
        for r in recs:
            r["dir"] = os.path.relpath(r["dir"], root)
        return recs

    assert records(out_ours, ours_root) == records(out_theirs, theirs_root) == records(out_wrap, wrap_root)
    assert len(records(out_ours, ours_root)) == len(scales)
