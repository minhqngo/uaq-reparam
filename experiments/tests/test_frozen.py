"""Frozen files: byte-identical to the versions registered before their data, and still passing their self-tests.

experiments/frozen.sha256 lists every frozen file. The registrations, the QKV analysis, the X4 preflight, the
experiment records and the LaTeX notes each pin some of them; every pin must agree with the manifest, so no frozen file can
change without a test failing.
"""
import ast
import re
from pathlib import Path

import pytest

from conftest import EXP, REPO, module_available, run_python, sha256

MANIFEST = {line.split()[1]: line.split()[0]
            for line in (EXP / "frozen.sha256").read_text().splitlines() if line.strip()}

# The code release leaves out the research records (experiment records, LaTeX notes) and the stored data. In a copy
# without them (no latex/ folder), pins in records it lacks and frozen data files it lacks are skipped, and say so;
# in the full repository every one is required.
FULL_REPO = (REPO / "latex").is_dir()

# Documents that pin a frozen file's hash, by file (paths from the repository root).
PIN_SOURCES = {
    "s2/s2_train.py": ["experiments/rev/preflight.sh"],
    "h100/analyze_s1.py": ["experiments/qkv/qkv_analysis.py"],
    "h100/results/qwen0.5b-instruct/responses.json": ["experiments/qkv/qkv_analysis.py", "experiments/qkv/qkv_run.sh"],
    "h100/results/math1.5b/responses.json": ["experiments/qkv/qkv_analysis.py", "experiments/qkv/qkv_run.sh"],
    "h100/results/math7b/responses.json": ["experiments/qkv/qkv_analysis.py", "experiments/qkv/qkv_run.sh"],
    "e2/e2_static.py": ["experiments/e2/RECORD.md", "latex/p1_experiments.tex"],
    "e2/e2_dynamic.py": ["experiments/e2/RECORD.md", "latex/p1_experiments.tex"],
    "e2/e2_policy.py": ["experiments/e2/RECORD.md", "latex/p1_experiments.tex"],
    "s3/h1_analysis.py": ["experiments/s3/RECORD.md", "latex/p1_experiments.tex"],
    "s3/h23_analysis.py": ["experiments/s3/RECORD.md", "latex/p1_experiments.tex"],
    "rev/x3_analysis.py": ["experiments/rev/registration.sha256", "latex/p1_experiments.tex"],
    "rev/x4_analysis.py": ["experiments/rev/registration.sha256", "latex/p1_experiments.tex"],
    "rev/x5_analysis.py": ["experiments/rev/registration.sha256", "latex/p1_experiments.tex"],
    "rev/x6_analysis.py": ["experiments/rev/registration.sha256", "latex/p1_experiments.tex",
                           "experiments/qkv/qkv_analysis.py"],
    "rev/x7_analysis.py": ["experiments/rev/registration.sha256", "latex/p1_experiments.tex"],
    "s4/s4_analysis.py": ["experiments/s4/s4_analysis.sha256", "latex/p1_s4.tex"],
    "s4/s4_m1_ties.py": ["experiments/s4/s4_m1_ties.sha256", "latex/p1_s4.tex"],
    "qkv/qkv_analysis.py": ["experiments/qkv/registration.sha256"],
    "qkv/eager_analysis.py": ["experiments/qkv/registration_eager.sha256"],
}

# Frozen analyses with a --self-test, and the modules each needs beyond the standard library.
SELF_TESTS = {
    "s3/h1_analysis.py": [], "s3/h23_analysis.py": [],
    "s4/s4_analysis.py": [], "s4/s4_m1_ties.py": [],
    "rev/x3_analysis.py": [], "rev/x4_analysis.py": ["numpy"], "rev/x5_analysis.py": [],
    "rev/x6_analysis.py": ["numpy"], "rev/x7_analysis.py": [],
    "qkv/qkv_analysis.py": ["numpy"], "qkv/eager_analysis.py": [],
    "e2/e2_static.py": ["numpy", "torch"], "e2/e2_dynamic.py": ["numpy", "torch"],
    "e2/e2_policy.py": ["numpy", "torch", "transformers"],
}


def test_manifest_is_complete():
    assert set(PIN_SOURCES) == set(MANIFEST), "every frozen file needs a manifest entry and a pin source"


@pytest.mark.parametrize("rel", sorted(MANIFEST))
def test_frozen_file_unchanged(rel):
    if not FULL_REPO and "/results/" in f"/{rel}" and not (EXP / rel).exists():
        pytest.skip(f"{rel} is data, which the code release leaves out")
    assert sha256(EXP / rel) == MANIFEST[rel], f"{rel} differs from its registered version"


@pytest.mark.parametrize("rel", sorted(PIN_SOURCES))
def test_pins_agree(rel):
    docs = PIN_SOURCES[rel]
    if not FULL_REPO:
        docs = [doc for doc in docs if (REPO / doc).exists()]
        if not docs:
            pytest.skip(f"{rel} is pinned only in research records, which the code release leaves out")
    for doc in docs:
        text = (REPO / doc).read_text(encoding="utf-8")
        assert MANIFEST[rel] in text, f"{doc} does not pin {rel} at {MANIFEST[rel][:16]}..."


def test_qkv_pins_are_parsed_correctly():
    """QKV checks its inputs at run time against these literals; they must name the manifest's hashes."""
    tree = ast.parse((EXP / "qkv/qkv_analysis.py").read_text(encoding="utf-8"))
    consts = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              for t in node.targets if isinstance(t, ast.Name) and t.id in ("FROZEN", "RESPONSES_SHA256")}
    assert consts["FROZEN"] == {"analyze_s1.py": MANIFEST["h100/analyze_s1.py"],
                                "x6_analysis.py": MANIFEST["rev/x6_analysis.py"]}
    for tag, digest in consts["RESPONSES_SHA256"].items():
        assert digest == MANIFEST[f"h100/results/{tag}/responses.json"]


def test_preflight_pin():
    m = re.search(r"^S2_SHA=([0-9a-f]{64})", (EXP / "rev/preflight.sh").read_text(), re.M)
    assert m and m.group(1) == MANIFEST["s2/s2_train.py"]


@pytest.mark.parametrize("rel", sorted(SELF_TESTS))
def test_self_test(rel, tmp_path):
    missing = [m for m in SELF_TESTS[rel] if not module_available(m)]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    script = EXP / rel
    # -I hides user-installed packages, so only standard-library analyses run isolated.
    run_python([script, "--self-test"], cwd=tmp_path, isolated=not SELF_TESTS[rel])
