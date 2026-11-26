#!/usr/bin/env python3
"""QKV addendum, registered analysis (README.md, "Addendum: the s = 2 check in eager mode").

  python -I eager_analysis.py [--results DIR] [--out FILE]
  python -I eager_analysis.py --self-test
DIR is results/ next to this file by default: eager/<tag>/ holds the eager-mode scores and <tag>/ the main (compiled)
run's. Report to <DIR>/eager/eager_analysis.txt and stdout. Standard library only.

Registered rules (fixed before any eager-mode score existed)
  validity: a score counts only if eager_check.txt marks its run EAGER (enforce_eager=True in the engine configuration
    and no torch.compile or CUDA-graph capture in its log; the last run of a file counts). A cell with a non-eager
    score is "invalid"; one with a missing or unusable score is "incomplete".
  per model and format (none = BF16, int8-qkv = Q/K/V-only INT8 W8A8):
    "exact" if <f>_s2 is bit-identical on every token to <f>_orig or to <f>_orig_repeat;
    "not exact" if it differs from both while those two are bit-identical;
    "masked by run-to-run variation" if those two differ as well.
  the compiled-variant reading of the main run's 0.5B s = 2 result: "supported" if both formats at 0.5B are "exact";
    "contradicted" if either is "not exact"; "inconclusive" otherwise.
  secondary: "s = 2 bit-identical in eager mode at all three sizes in both formats" holds if all six cells are "exact".
  descriptive: the eager scores of the original against the main run's compiled ones (mean |d|, share identical).
--models exists for smoke tests only; the report marks a non-registered setting.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REG_MODELS = (("qwen0.5b-instruct", "Qwen2.5-0.5B-Instruct"), ("math1.5b", "Qwen2.5-Math-1.5B"),
              ("math7b", "Qwen2.5-Math-7B"))
KEY_TAG = "qwen0.5b-instruct"     # the size whose main-run s = 2 verdict the addendum tests
FORMATS = (("none", "BF16"), ("int8-qkv", "Q/K/V-only INT8"))
VARIANTS = ("orig", "s2", "orig_repeat")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lp(path, lengths=None):
    """Per-sequence log-probs of an e0_logprobs.py score file: (list, None) or (None, reason)."""
    if not os.path.isfile(path):
        return None, "missing"
    try:
        with open(path) as f:
            d = json.load(f)
        lp = [[float(v) for v in seq] for seq in d["logprobs"]]
    except (OSError, ValueError, TypeError, KeyError) as e:
        return None, f"unreadable ({type(e).__name__})"
    if not all(math.isfinite(v) for seq in lp for v in seq):
        return None, "non-finite values"
    if lengths is not None and [len(s) for s in lp] != lengths:
        return None, "not aligned with the main run's scores"
    return lp, None


def compare(a, b):
    n = same = 0
    tot = mx = 0.0
    for sa, sb in zip(a, b):
        for x, y in zip(sa, sb):
            d = abs(x - y)
            n += 1
            tot += d
            same += d == 0.0
            mx = max(mx, d)
    return {"mean_abs": tot / n if n else 0.0, "identical": same / n if n else 1.0, "max_abs": mx,
            "all_identical": same == n}


def ctxt(c):
    return f"mean |d| {c['mean_abs']:.2e}, {100 * c['identical']:.2f}% identical, max |d| {c['max_abs']:.2e}"


def parse_eager_check(path):
    """score file name -> True if its last run is marked EAGER."""
    out = {}
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("EAGER", "NOT-EAGER"):
                    out[parts[1]] = parts[0] == "EAGER"
    return out


def cell_verdict(s2_o, s2_r, o_r):
    if s2_o["all_identical"] or s2_r["all_identical"]:
        return "exact"
    if o_r["all_identical"]:
        return "not exact"
    return "masked by run-to-run variation"


def analyze_model(tag, label, root, out):
    eres, mres = os.path.join(root, "eager", tag), os.path.join(root, tag)
    out(f"\n== {tag} ({label})")
    ref, why = load_lp(os.path.join(mres, "score_none_orig.json"))
    lengths = [len(s) for s in ref] if ref is not None else None
    if lengths is None:
        out(f"  the main run's none_orig: {why}; alignment not checked")
    eager = parse_eager_check(os.path.join(eres, "eager_check.txt"))
    row = {"tag": tag, "cells": {}}
    for f, flabel in FORMATS:
        runs, incomplete, invalid = {}, [], []
        for v in VARIANTS:
            name = f"score_{f}_{v}.json"
            lp, why = load_lp(os.path.join(eres, name), lengths)
            if lp is None:
                incomplete.append(f"{name} ({why})")
                continue
            if eager.get(name) is not True:
                invalid.append(f"{name} (not marked EAGER)")
            runs[v] = lp
        cell = {}
        out(f"  {flabel} ({f}):")
        if incomplete:
            cell["verdict"] = "incomplete"
            out(f"    missing or unusable: {', '.join(incomplete)}")
        else:
            s2_o, s2_r, o_r = (compare(runs["s2"], runs["orig"]), compare(runs["s2"], runs["orig_repeat"]),
                               compare(runs["orig"], runs["orig_repeat"]))
            out(f"    s2 vs orig: {ctxt(s2_o)}")
            out(f"    s2 vs orig_repeat: {ctxt(s2_r)}")
            out(f"    orig vs orig_repeat (run-to-run): {ctxt(o_r)}")
            cell.update(s2_vs_orig=s2_o, s2_vs_repeat=s2_r, orig_vs_repeat=o_r)
            cell["verdict"] = "invalid" if invalid else cell_verdict(s2_o, s2_r, o_r)
            if invalid:
                out(f"    not eager: {', '.join(invalid)}")
        comp, _ = load_lp(os.path.join(mres, f"score_{f}_orig.json"), lengths)
        if comp is not None and "orig" in runs:
            cell["eager_vs_compiled"] = compare(runs["orig"], comp)
            out(f"    descriptive, eager vs compiled original: {ctxt(cell['eager_vs_compiled'])}")
        out(f"    -> {cell['verdict']}")
        row["cells"][f] = cell
    return row


def reading(rows):
    by_tag = {r["tag"]: r for r in rows}
    key = by_tag.get(KEY_TAG)
    if key is None:
        return "inconclusive (no 0.5B cells)", "not determined"
    v = [key["cells"][f]["verdict"] for f, _ in FORMATS]
    if all(x == "exact" for x in v):
        main = "supported"
    elif any(x == "not exact" for x in v):
        main = "contradicted"
    else:
        main = "inconclusive"
    allv = [r["cells"][f]["verdict"] for r in rows for f, _ in FORMATS]
    if len(rows) == len(REG_MODELS) and all(x == "exact" for x in allv):
        sec = "holds"
    elif any(x in ("incomplete", "invalid") for x in allv) or len(rows) != len(REG_MODELS):
        sec = "not determined"
    else:
        sec = "does not hold"
    return main, sec


def run(root, models, registered, out_path):
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out("QKV addendum: UAQ at s = 2 in eager mode (registered analysis, README.md)")
    out(f"eager_analysis.py SHA-256 {sha256_file(os.path.abspath(__file__))}")
    out(f"results: {root}")
    if not registered:
        out("NOT THE REGISTERED ANALYSIS: models differ from the registration")
    rows = [analyze_model(t, lab, root, out) for t, lab in models]
    out("\n== Summary")
    out("{:<18} {:<32} {:<32}".format("model", "BF16", "Q/K/V-only INT8"))
    for r in rows:
        out("{:<18} {:<32} {:<32}".format(r["tag"], r["cells"]["none"]["verdict"], r["cells"]["int8-qkv"]["verdict"]))
    main, sec = reading(rows) if registered else ("not judged (non-registered settings)",) * 2
    out(f"\nCompiled-variant reading of the main run's 0.5B s = 2 result: {main}")
    out(f"s = 2 bit-identical in eager mode at all three sizes in both formats: {sec}")
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return rows, main, sec


# -------------------------------------------------------------------------------------------------- self-test
def _write(path, lp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"logprobs": lp}, f)


def _synth(root, tag, mode, seed, eager_ok=True, drop=None):
    """mode: exact (all identical), not_exact (s2 differs, repeat identical), masked (repeat and s2 differ),
    exact_rep (s2 equals the repeat, which differs from the original)."""
    import random
    rng = random.Random(seed)
    base = [[math.log(rng.uniform(0.05, 1.0)) for _ in range(rng.randint(20, 60))] for _ in range(40)]
    bump = lambda x: [[v + (1e-4 if rng.random() < 0.01 else 0.0) for v in s] for s in x]  # noqa: E731
    _write(os.path.join(root, tag, "score_none_orig.json"), base)                   # main run, compiled
    _write(os.path.join(root, tag, "score_int8-qkv_orig.json"), bump(base))
    orig = base
    rep, s2 = {"exact": (orig, orig), "not_exact": (orig, bump(orig)), "masked": (bump(orig), bump(orig)),
               "exact_rep": (bump(orig), None)}[mode]
    s2 = rep if s2 is None else s2
    lines = []
    for f in ("none", "int8-qkv"):
        for v, lp in (("orig", orig), ("s2", s2), ("orig_repeat", rep)):
            name = f"score_{f}_{v}.json"
            if name != drop:
                _write(os.path.join(root, "eager", tag, name), lp)
            lines.append(f"{'EAGER' if eager_ok or v != 's2' else 'NOT-EAGER'} {name} enforce_eager=True "
                         f"compile_or_cudagraph=no")
    with open(os.path.join(root, "eager", tag, "eager_check.txt"), "w") as fh:
        fh.write("NOT-EAGER score_none_orig.json enforce_eager=no compile_or_cudagraph=yes\n")  # superseded retry
        fh.write("\n".join(lines) + "\n")


def self_test():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("ok    " if cond else "FAIL  ") + msg)
        ok &= bool(cond)

    tmp = tempfile.mkdtemp(prefix="qkv_eager_selftest_")
    try:
        cases = (("a", "exact", {}), ("b", "not_exact", {}), ("c", "masked", {}), ("d", "exact_rep", {}),
                 ("e", "exact", {"eager_ok": False}), ("f", "exact", {"drop": "score_int8-qkv_s2.json"}))
        for i, (t, mode, kw) in enumerate(cases):
            _synth(tmp, t, mode, i, **kw)
        rows, _, _ = run(tmp, [(t, t) for t, _, _ in cases], False, None)
        r = {x["tag"]: x["cells"] for x in rows}
        print()
        check(r["a"]["none"]["verdict"] == "exact" and r["a"]["int8-qkv"]["verdict"] == "exact", "a: exact")
        check(r["b"]["none"]["verdict"] == "not exact", "b: not exact")
        check(r["c"]["none"]["verdict"] == "masked by run-to-run variation", "c: masked")
        check(r["d"]["none"]["verdict"] == "exact", "d: exact against the repeat")
        check(r["e"]["none"]["verdict"] == "invalid", "e: invalid (s2 not eager)")
        check(r["f"]["int8-qkv"]["verdict"] == "incomplete" and r["f"]["none"]["verdict"] == "exact",
              "f: incomplete cell, other cell exact")
        check(r["a"]["none"]["eager_vs_compiled"]["all_identical"], "a: descriptive eager vs compiled (BF16 equal)")
        check(not r["a"]["int8-qkv"]["eager_vs_compiled"]["all_identical"], "a: descriptive eager vs compiled (differ)")
        mk = lambda vs: [{"tag": tg, "cells": {"none": {"verdict": v1}, "int8-qkv": {"verdict": v2}}}  # noqa: E731
                         for tg, (v1, v2) in zip([m for m, _ in REG_MODELS], vs)]
        check(reading(mk([("exact", "exact")] * 3)) == ("supported", "holds"), "reading: supported, holds")
        check(reading(mk([("exact", "not exact"), ("exact", "exact"), ("exact", "exact")]))[0] == "contradicted",
              "reading: contradicted")
        check(reading(mk([("exact", "masked by run-to-run variation")] + [("exact", "exact")] * 2)) ==
              ("inconclusive", "does not hold"), "reading: inconclusive, does not hold")
        check(reading(mk([("exact", "exact"), ("invalid", "exact"), ("exact", "exact")])) ==
              ("supported", "not determined"), "reading: supported, secondary not determined")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nself-test " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", help="report (default <results>/eager/eager_analysis.txt; '-' for stdout only)")
    ap.add_argument("--models", nargs="+", help="smoke tests only: model tags instead of the registered ones")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    models = REG_MODELS if not a.models else tuple((m, dict(REG_MODELS).get(m, m)) for m in a.models)
    registered = models == REG_MODELS
    out_path = None if a.out == "-" else (a.out or os.path.join(a.results, "eager", "eager_analysis.txt"))
    run(os.path.abspath(a.results), models, registered, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
