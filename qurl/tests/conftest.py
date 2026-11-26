"""pytest configuration: the CUDA skip marker and a clean QURL_* environment.

Tests marked as_run compare with the experiment code as it ran (as_run.py); they fail, not skip, without it.
"""
import os
import sys

import pytest
import torch

sys.dont_write_bytecode = True   # never write bytecode, in particular not next to the experiment code
torch.set_num_threads(1)         # the models are tiny: more threads only add overhead (and the comparisons are
#                                  between runs in this process, so the thread count cannot affect them)


def pytest_runtest_setup(item):
    if item.get_closest_marker("gpu") and not torch.cuda.is_available():
        pytest.skip("needs CUDA")


@pytest.fixture(autouse=True)
def clean_qurl_env(monkeypatch):
    """No QURL_* variable of the outer environment leaks into a test; no Hugging Face Hub access."""
    for k in list(os.environ):
        if k.startswith("QURL_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
