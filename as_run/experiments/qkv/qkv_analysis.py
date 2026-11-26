#!/usr/bin/env python3
"""QKV, registered analysis (README.md): does UAQ reduce the mismatch of INT8 W8A8 rollouts on Q/K/V only?

  python -I qkv_analysis.py [--results DIR] [--s1 DIR] [--out FILE] [--json FILE]
  python -I qkv_analysis.py --self-test
Defaults: --results results/ next to this file (one folder per model tag, as qkv_run.sh writes it), --s1
../h100/results (S1's results), report to <results>/qkv_analysis.txt and stdout, key numbers to
<results>/qkv_summary.json. Needs numpy.

Reused unchanged, imported read-only after a SHA-256 check: S1's analyze_s1.py (load, metrics, boot_ratio: S1's
metrics and paired sequence bootstrap) and X6's x6_analysis.py (judge, read_checkpoints: X6's registered rule for
re-rounding draws).

Ratios R = M(UAQ checkpoint) / M(original), each quantized run against the BF16 policy of its own checkpoint:
  mad  mean |log mu - log pi| (primary)
  k3   mean (r - 1) - log r, r = mu / pi, the KL(pi || mu) estimate, weighted per token by pi_s / pi_orig for UAQ
       checkpoints (secondary); k1 = mean log pi - log mu likewise (descriptive)
  95% CI: S1's paired percentile bootstrap over responses, 2000 resamples, numpy default_rng(0).
Registered rules (README.md, fixed before any Q/K/V-only score existed)
  primary, per model, R_mad at s = 1.5: "no reduction" if the 95% CI lies within [0.90, 1.10]; "s-fold-like
    reduction" if it lies entirely below (1 + 1/s)/2 = 5/6; "increase" if entirely above 1.10; "partial" otherwise.
    Overall: "Theorem 1 supported over QuRL's account" if all three models give "no reduction"; "QuRL's account
    supported" if all three give "s-fold-like reduction"; otherwise "mixed", read per model.
  secondary: R_k3 with the same rule, [0.80, 1.25] and (1 + 1/s^2)/2 = 13/18.
    s = 2: the stored checkpoint (no Q/K/V code changed, scales exactly halved, norm gains exactly 2 gamma, other
    tensors identical), then the log-probs: "exact" if int8-qkv_s2 is bit-identical to int8-qkv_orig or to
    int8-qkv_orig_repeat on every token; "not exact" if it differs from both while those two are bit-identical;
    "masked by run-to-run variation" if those two differ as well.
    draws (at least 8 usable): X6's judge for R at s = 1.5 (consistent with re-rounding noise / borderline /
    systematic); the draws' mean with its 95% t-interval, read with the primary bands.
  descriptive: share phi = M(int8-qkv_orig) / M(int8-w8a8_orig), both against none_orig; QuRL's whole-model reference
    M(e') / M(e_whole) with e' = e_whole - (1 - 1/s) e_qkv per token; reproduction of S1 (this run's none_orig and
    int8-w8a8_orig against S1's files, within S1's shuffled floor); k1, the estimator check mean(r - 1), the error
    correlation, the batch-order floors and the kernels.
  invalid: a vLLM layer check not passed for int8_qkv_{orig,s2,s1.5}, responses that are not S1's, or int8-qkv_orig
    within 1e-3 of none_orig (mean |d|, S1's guard); incomplete: a stage-A file missing or unusable. A draw that is
    missing, fails its layer check or quantized nothing is dropped.
--models, --draws and --boot exist for smoke tests only; the report marks any non-registered setting.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = 1.5
REG_MODELS = (("qwen0.5b-instruct", "Qwen2.5-0.5B-Instruct"), ("math1.5b", "Qwen2.5-Math-1.5B"),
              ("math7b", "Qwen2.5-Math-7B"))
REG_DRAWS = (1.45, 1.46, 1.47, 1.48, 1.49, 1.51, 1.52, 1.53, 1.54, 1.55)
RESPONSES_SHA256 = {"qwen0.5b-instruct": "b50f555ec0bd7b6b8636170978904d5f120e094a2a063b8e6678c57e48b91f4d",
                    "math1.5b": "4e73019d9df113e70ef798a594fe1726326c71db7f38c7a94b430867e2ff0d30",
                    "math7b": "5555363af1748a3e566fa42fff2e50f8bb6fd38757df9eb9763543e4aafe8a13"}
FROZEN = {"analyze_s1.py": "79d7df77326b4f01abf716c397913d01368956233ef517eb6c80518d3f7ee6ef",
          "x6_analysis.py": "2c6cfe916bc83a1d422e7407cc55c86c82f6c9ed894f7a06354525442dd2c465"}
N_MIN = 8
BOOT = 2000
NOT_QUANTIZED = 1e-3
BANDS = {"mad": (0.90, 1.10, (1 + 1 / S) / 2, 1 / S), "k3": (0.80, 1.25, (1 + 1 / S ** 2) / 2, 1 / S ** 2)}
STAGE_A = ("none_orig", "none_s2", "none_s1.5", "int8-qkv_orig", "int8-qkv_s2", "int8-qkv_orig_repeat",
           "int8-qkv_s1.5", "int8-qkv_orig_shuffled", "int8-w8a8_orig")
QKV_CKPTS = ("int8_qkv_orig", "int8_qkv_s2", "int8_qkv_s1.5")
S1 = X6 = None      # the frozen modules, set by load_frozen()


# ------------------------------------------------------------------------------------------------- frozen code
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_frozen(path, sha):
    got = sha256_file(path)
    if got != sha:
        raise SystemExit(f"{path}: SHA-256 {got} is not the frozen {sha}; refusing to use it")
    spec = importlib.util.spec_from_file_location("frozen_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frozen(s1_code, x6_code):
    global S1, X6
    S1 = import_frozen(s1_code, FROZEN["analyze_s1.py"])
    X6 = import_frozen(x6_code, FROZEN["x6_analysis.py"])


# ---------------------------------------------------------------------------------------------------- helpers
def band(lo, hi, metric):
    """Registered verdict for a 95% CI [lo, hi] of a ratio."""
    b_lo, b_hi, mid, _ = BANDS[metric]
    if b_lo <= lo and hi <= b_hi:
        return "no reduction"
    if hi < mid:
        return "s-fold-like reduction"
    if lo > b_hi:
        return "increase"
    return "partial"


def sfold_share(r, metric):
    """f = (1 - R) / (1 - R_sfold): 0 for Theorem 1, 1 for an s-fold reduction."""
    return (1.0 - r) / (1.0 - BANDS[metric][3])


def overall(verdicts):
    if len(verdicts) != len(REG_MODELS) or any(v is None for v in verdicts):
        return "incomplete: not every model has a primary verdict"
    if all(v == "no reduction" for v in verdicts):
        return "Theorem 1 supported over QuRL's account"
    if all(v == "s-fold-like reduction" for v in verdicts):
        return "QuRL's account supported"
    return "mixed: " + ", ".join(verdicts)


def load_run(path, lengths):
    """Per-sequence log-probs (S1's load) or (None, reason)."""
    if not os.path.isfile(path):
        return None, "missing"
    try:
        lp = S1.load(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"unreadable ({type(e).__name__})"
    if lengths is not None and [len(x) for x in lp] != lengths:
        return None, "not aligned with S1's responses"
    if not all(np.all(np.isfinite(x)) for x in lp):
        return None, "non-finite values"
    return lp, None


def tokcmp(a, b):
    x, y = np.concatenate(a), np.concatenate(b)
    d = np.abs(x - y)
    return {"mean_abs": float(d.mean()), "identical": float(np.mean(x == y)), "max_abs": float(d.max()),
            "all_identical": bool(np.array_equal(x, y))}


def ctxt(c):
    return f"mean |d| {c['mean_abs']:.2e}, {100 * c['identical']:.2f}% identical, max |d| {c['max_abs']:.2e}"


def ratio(num, den, n_tok, idx):
    """sum(num) / sum(den) with S1's 95% percentile CI and the bootstrap SD."""
    b = S1.boot_ratio(num, den, n_tok, idx)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"r": float(num.sum() / den.sum()), "lo": float(lo), "hi": float(hi), "sd": float(b.std(ddof=1))}


def rtxt(x):
    return f"{x['r']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"


def read_lines(path):
    if not os.path.isfile(path):
        return []
    with open(path, errors="replace") as f:
        return f.read().splitlines()


def parse_layer_checks(path):
    """checkpoint name -> True if every check_int8_qkv.py `layers` line for it says PASS."""
    out = {}
    for line in read_lines(path):
        m = re.match(r"^(PASS|FAIL) (\S+?):", line)
        if m:
            out[m.group(2)] = out.get(m.group(2), True) and m.group(1) == "PASS"
    return out


CODES_RE = re.compile(r"^codes s=(\S+) (\S+): qkv_codes_changed (\d+) of (\d+) \(\S+\); max_rel_scale_err (\S+); "
                      r"norm_gains_not_s_gamma (\d+) of (\d+); other_tensors_differing (\d+) of (\d+); "
                      r"tensor_names_differing (\d+)")


def parse_codes(path):
    out = {}
    for line in read_lines(path):
        m = CODES_RE.match(line)
        if m:
            g = m.groups()
            out[g[0]] = {"ckpt": g[1], "changed": int(g[2]), "n": int(g[3]), "scale_err": float(g[4]),
                         "norm_bad": int(g[5]), "n_norm": int(g[6]), "other_bad": int(g[7]), "n_other": int(g[8]),
                         "names": int(g[9])}
    return out


def parse_same(path):
    out = {}
    for line in read_lines(path):
        m = re.match(r"^same (\S+) vs (\S+): .* bit-identical in (\d+) of (\d+) tensors", line)
        if m:
            out[m.group(1)] = (int(m.group(3)), int(m.group(4)))
    return out


def parse_kernels(path):
    lines = read_lines(path)
    n_int8 = sum("for CompressedTensorsW8A8Int8" in x for x in lines)
    n_cut = sum("Selected CutlassInt8ScaledMMLinearKernel for CompressedTensorsW8A8Int8" in x for x in lines)
    return n_cut, n_int8


# --------------------------------------------------------------------------------------------------- analysis
def analyze_model(tag, label, root, s1_root, draws, n_boot, registered, out):
    res, s1d, dres = os.path.join(root, tag), os.path.join(s1_root, tag), os.path.join(root, tag, "draws")
    row = {"tag": tag, "model": label, "status": "valid", "problems": []}
    out(f"\n== {tag} ({label})")

    # -- responses and stage-A files
    lengths, rtx = None, []
    s1_resp = os.path.join(s1d, "responses.json")
    if os.path.isfile(s1_resp):
        sha = sha256_file(s1_resp)
        with open(s1_resp) as f:
            lengths = [len(d["response_ids"]) for d in json.load(f)]
        if registered and sha != RESPONSES_SHA256.get(tag):
            row["problems"].append("S1's responses.json is not the registered one")
        rec = read_lines(os.path.join(res, "responses.sha256"))
        if rec and rec[0].split()[0] == sha:
            rtx.append("the run scored S1's responses (SHA-256 match)")
        else:
            row["problems"].append("the run's responses are not S1's (or their SHA-256 was not recorded)")
    else:
        row["problems"].append("S1's responses.json not found")
    runs, bad = {}, []
    for k in STAGE_A:
        lp, why = load_run(os.path.join(res, f"score_{k}.json"), lengths)
        if lp is None:
            bad.append(f"{k} ({why})")
        else:
            runs[k] = lp
            lengths = lengths or [len(x) for x in lp]
    if not lengths:
        out("no usable data")
        row["status"] = "incomplete"
        return row
    n_seq, N = len(lengths), int(sum(lengths))
    out(f"data: {n_seq} responses, {N} response tokens; " + "; ".join(rtx or ["-"]))
    checks = parse_layer_checks(os.path.join(res, "int8_qkv_check.txt"))
    not_passed = [c for c in QKV_CKPTS if checks.get(c) is not True]
    if not_passed:
        row["problems"].append(f"vLLM layer check not passed for {', '.join(not_passed)}")
    if bad:
        row["status"] = "incomplete"
        out(f"stage A: missing or unusable: {', '.join(bad)}")
    have = lambda *ks: all(k in runs for k in ks)  # noqa: E731

    n_tok = np.array(lengths, dtype=np.float64)
    idx = np.random.default_rng(0).integers(0, n_seq, size=(n_boot, n_seq))
    pi_o = runs.get("none_orig")
    m_o = S1.metrics(runs["int8-qkv_orig"], pi_o) if have("int8-qkv_orig", "none_orig") else None
    if m_o is not None and m_o["mad"].sum() / N < NOT_QUANTIZED:
        row["problems"].append(f"int8-qkv_orig is within {NOT_QUANTIZED:g} of none_orig: nothing was quantized")
    if row["problems"]:
        row["status"] = "invalid"
    out(f"status: {row['status']}" + (f" ({'; '.join(row['problems'])})" if row["problems"] else ""))

    # -- checks and sizes
    same = parse_same(os.path.join(res, "int8_qkv_same.txt"))
    n_cut, n_int8 = parse_kernels(os.path.join(res, "kernels.txt"))
    dn_cut, dn_int8 = parse_kernels(os.path.join(dres, "kernels.txt"))
    out("checks: vLLM layer check " + ", ".join(f"{c} {'PASS' if checks.get(c) else 'not passed'}" for c in QKV_CKPTS)
        + "; Q/K/V codes and scales identical to S1's whole-model INT8 checkpoint: "
        + (", ".join(f"{k.replace('int8_qkv_', '')} {a}/{b}" for k, (a, b) in sorted(same.items())) or "not checked")
        + f"; INT8 kernel CUTLASS in {n_cut + dn_cut} of {n_int8 + dn_int8} INT8 engine starts")
    row["kernels"] = [n_cut + dn_cut, n_int8 + dn_int8]
    row["same_as_s1"] = {k: list(v) for k, v in same.items()}
    if m_o is not None and have("int8-w8a8_orig"):
        m_w = S1.metrics(runs["int8-w8a8_orig"], pi_o)
        row["mismatch"] = {"qkv": {k: float(m_o[k].sum() / N) for k in ("mad", "k3")},
                           "whole": {k: float(m_w[k].sum() / N) for k in ("mad", "k3")}}
        out(f"mismatch of the original against its BF16 policy: Q/K/V-only INT8 mad {row['mismatch']['qkv']['mad']:.4e}, "
            f"k3 {row['mismatch']['qkv']['k3']:.4e}; whole-model INT8 mad {row['mismatch']['whole']['mad']:.4e}, "
            f"k3 {row['mismatch']['whole']['k3']:.4e}")
    else:
        m_w = None
    if have("int8-qkv_orig", "int8-qkv_orig_shuffled"):
        c = tokcmp(runs["int8-qkv_orig"], runs["int8-qkv_orig_shuffled"])
        row["floor_shuffled"] = c
        out(f"batch-order floor, int8-qkv_orig vs shuffled: {ctxt(c)}")

    # -- s = 2 exactness
    out("\ns = 2 exactness (registered)")
    c2 = parse_codes(os.path.join(res, "int8_qkv_codes.txt")).get("2")
    if c2 is None:
        stored = None
        out("  stored checkpoint: no check found")
    else:
        stored = (c2["changed"] == 0 and c2["scale_err"] == 0.0 and c2["norm_bad"] == 0 and c2["other_bad"] == 0
                  and c2["names"] == 0)
        out(f"  stored checkpoint: Q/K/V codes changed {c2['changed']} of {c2['n']}; max relative scale error "
            f"{c2['scale_err']:.3e}; norm gains not 2*gamma {c2['norm_bad']} of {c2['n_norm']}; other tensors "
            f"differing {c2['other_bad']} of {c2['n_other']} -> {'PASS' if stored else 'FAIL'}")
    ex = None
    if have("int8-qkv_orig", "int8-qkv_s2", "int8-qkv_orig_repeat"):
        a_o = tokcmp(runs["int8-qkv_s2"], runs["int8-qkv_orig"])
        a_r = tokcmp(runs["int8-qkv_s2"], runs["int8-qkv_orig_repeat"])
        o_r = tokcmp(runs["int8-qkv_orig"], runs["int8-qkv_orig_repeat"])
        out(f"  int8-qkv_s2 vs int8-qkv_orig: {ctxt(a_o)}")
        out(f"  int8-qkv_s2 vs int8-qkv_orig_repeat: {ctxt(a_r)}")
        out(f"  int8-qkv_orig vs int8-qkv_orig_repeat (run-to-run): {ctxt(o_r)}")
        if stored is None:
            ex = "no verdict (stored-code check missing)"
        elif not stored:
            ex = "not exact (stored checkpoint)"
        elif a_o["all_identical"] or a_r["all_identical"]:
            ex = "exact"
        elif o_r["all_identical"]:
            ex = "not exact"
        else:
            ex = "masked by run-to-run variation"
        row["s2"] = {"verdict": ex, "vs_orig": a_o, "vs_repeat": a_r, "orig_vs_repeat": o_r}
    if have("none_orig", "none_s2"):
        c = tokcmp(runs["none_s2"], runs["none_orig"])
        out(f"  BF16 (descriptive) none_s2 vs none_orig: {ctxt(c)}")
        row.setdefault("s2", {})["bf16"] = c
    out(f"  -> {ex or 'no verdict (files missing)'}")

    # -- s = 1.5 ratios
    out("\ns = 1.5 (registered): ratio UAQ / original, each against its own BF16 policy (k3, k1 importance-weighted)")
    row["ratios"] = {}
    e_o = e_s = None
    if m_o is not None and have("none_s1.5", "int8-qkv_s1.5"):
        pi_s = runs["none_s1.5"]
        w_s = [np.exp(s - o) for s, o in zip(pi_s, pi_o)]
        m_s = S1.metrics(runs["int8-qkv_s1.5"], pi_s, w_s)
        hdr = "  {:<6} {:>11} {:>11} {:>23} {:>6}  {}"
        out(hdr.format("metric", "original", "UAQ s=1.5", "ratio [95% CI]", "f", "verdict"))
        for key in ("mad", "k3", "k1"):
            x = ratio(m_s[key], m_o[key], n_tok, idx)
            x.update(orig=float(m_o[key].sum() / N), uaq=float(m_s[key].sum() / N))
            if key in BANDS:
                x["f"], x["verdict"] = sfold_share(x["r"], key), band(x["lo"], x["hi"], key)
                if row["status"] != "valid":
                    x["verdict"] += f" ({row['status']})"
            row["ratios"][key] = x
            out(hdr.format(key, f"{x['orig']:.4e}", f"{x['uaq']:.4e}", rtxt(x),
                           f"{x['f']:+.2f}" if "f" in x else "", x.get("verdict", "(descriptive)")
                           + ("   <- primary" if key == "mad" else "")))
        out(f"  s-fold references: mad {1 / S:.3f}, k3 {1 / S ** 2:.3f}; bands: mad [0.90, 1.10], below "
            f"{BANDS['mad'][2]:.3f}; k3 [0.80, 1.25], below {BANDS['k3'][2]:.3f}; f = share of the s-fold reduction")
        chk = []
        for name, m in (("orig", m_o), ("s1.5", m_s)):
            cv = m["k3"] - m["k1"]
            lo, hi = np.quantile(cv[idx].sum(1) / n_tok[idx].sum(1), [0.025, 0.975])
            chk.append(f"{name} {cv.sum() / N:+.1e} [{lo:+.1e}, {hi:+.1e}]")
        out("  estimator check, mean(r - 1) (0 if tokens ~ scored pi): " + "; ".join(chk))
        e_o = np.concatenate(runs["int8-qkv_orig"]) - np.concatenate(pi_o)
        e_s = np.concatenate(runs["int8-qkv_s1.5"]) - np.concatenate(pi_s)
        row["error_corr"] = float(np.corrcoef(e_o, e_s)[0, 1])
        out(f"  per-token error correlation (orig, s=1.5) {row['error_corr']:.3f}; |e| smaller after UAQ on "
            f"{100 * np.mean(np.abs(e_s) < np.abs(e_o)):.1f}% of tokens, larger on "
            f"{100 * np.mean(np.abs(e_s) > np.abs(e_o)):.1f}%")
        row["bf16_shift_s1.5"] = tokcmp(pi_s, pi_o)["mean_abs"]
    else:
        out("  files missing: no ratio")

    # -- re-rounding draws
    out("\nre-rounding draws (secondary; X6's registered rule)")
    row["draws"] = {}
    if row["ratios"].get("mad"):
        dchecks = parse_layer_checks(os.path.join(dres, "int8_qkv_check.txt"))
        cc = X6.read_checkpoints(os.path.join(dres, "checkpoints.jsonl"))
        cc15 = X6.read_checkpoints(os.path.join(res, "checkpoints.jsonl")) or X6.read_checkpoints(
            os.path.join(s1d, "checkpoints.jsonl"))
        hdr = "  {:<8} {:>10} {:>8} {:>10} {:>10} {:>10}"
        out(hdr.format("draw", "BF16 shift", "IS mean", "codes chg", "mad ratio", "k3 ratio"))
        null, dropped = {"mad": [], "k3": []}, []
        for s in draws:
            nm = f"s{s:g}"
            pn, why_n = load_run(os.path.join(dres, f"score_none_{nm}.json"), lengths)
            pq, why_q = load_run(os.path.join(dres, f"score_int8-qkv_{nm}.json"), lengths)
            if pn is None or pq is None:
                dropped.append(f"{nm} ({why_n or why_q})")
                continue
            if dchecks.get(f"int8_qkv_{nm}") is not True:
                dropped.append(f"{nm} (layer check not passed)")
                continue
            w = [np.exp(a - b) for a, b in zip(pn, pi_o)]
            m = S1.metrics(pq, pn, w)
            if m["mad"].sum() / N < NOT_QUANTIZED:
                dropped.append(f"{nm} (quantized nothing)")
                continue
            rj = {k: float(m[k].sum() / m_o[k].sum()) for k in ("mad", "k3")}
            for k in null:
                null[k].append(rj[k])
            chg = cc.get(round(s, 6), (None, None))[0]
            out(hdr.format(f"s={s:g}", f"{tokcmp(pn, pi_o)['mean_abs']:.3e}", f"{np.concatenate(w).mean():.4f}",
                           "-" if chg is None else f"{chg:.4f}", f"{rj['mad']:.4f}", f"{rj['k3']:.4f}"))
            row["draws"].setdefault("per_draw", {})[nm] = rj
        chg15 = cc15.get(round(S, 6), (None, None))[0]
        out(hdr.format("s=1.5", f"{row['bf16_shift_s1.5']:.3e}", f"{np.concatenate(w_s).mean():.4f}",
                       "-" if chg15 is None else f"{chg15:.4f}", f"{row['ratios']['mad']['r']:.4f}",
                       f"{row['ratios']['k3']['r']:.4f}") + "   (observed)")
        if dropped:
            out(f"  dropped: {', '.join(dropped)}")
        for key in ("mad", "k3"):
            j = X6.judge(row["ratios"][key]["r"], null[key], N_MIN)
            loc = band(*j["mean_ci"], key) if j["n"] >= N_MIN else f"no verdict (n = {j['n']} < {N_MIN})"
            j["location"] = loc
            row["draws"][key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in j.items()}
            if j["n"] >= 2:
                out(f"  {key}: draws n {j['n']}, mean {j['mean']:.4f}, SD {j['sd']:.4f}, range [{j['min']:.4f}, "
                    f"{j['max']:.4f}]; mean 95% CI [{j['mean_ci'][0]:.4f}, {j['mean_ci'][1]:.4f}] -> {loc}")
                out(f"       R(1.5) {row['ratios'][key]['r']:.4f}: rank {j.get('rank', '-')} of {j['n'] + 1}, "
                    f"p_emp {j.get('p_emp', float('nan')):.3f}, 95% PI [{j['pi'][0]:.4f}, {j['pi'][1]:.4f}], "
                    f"p_PI {j.get('p_pi', float('nan')):.3f} -> {j['verdict']}")
                out(f"       response-sampling SD of R(1.5) {row['ratios'][key]['sd']:.4f}; re-rounding SD of the "
                    f"draws {j['sd']:.4f}")
            else:
                out(f"  {key}: {j['n']} usable draws -> {j['verdict']}")
    else:
        out("  no s = 1.5 ratio: skipped")

    # -- descriptive: share, QuRL's whole-model reference, reproduction of S1
    out("\ndescriptive")
    if m_o is not None and m_w is not None:
        row["share"] = {k: ratio(m_o[k], m_w[k], n_tok, idx) for k in ("mad", "k3")}
        out(f"  share of S1's whole-model INT8 mismatch carried by Q/K/V-only INT8 (original checkpoint): "
            f"mad {rtxt(row['share']['mad'])}, k3 {rtxt(row['share']['k3'])}")
        mu_cf = [p + (w - p) - (1 - 1 / S) * (q - p)
                 for p, w, q in zip(pi_o, runs["int8-w8a8_orig"], runs["int8-qkv_orig"])]
        m_cf = S1.metrics(mu_cf, pi_o)
        row["qurl_whole_reference"] = {k: ratio(m_cf[k], m_w[k], n_tok, idx) for k in ("mad", "k3")}
        s1r = {k: load_run(os.path.join(s1d, f"score_{k}.json"), lengths)[0]
               for k in ("none_orig", "none_s1.5", "int8-w8a8_orig", "int8-w8a8_s1.5")}
        meas = ""
        if all(v is not None for v in s1r.values()):
            w1 = [np.exp(s - o) for s, o in zip(s1r["none_s1.5"], s1r["none_orig"])]
            m1o = S1.metrics(s1r["int8-w8a8_orig"], s1r["none_orig"])
            m1s = S1.metrics(s1r["int8-w8a8_s1.5"], s1r["none_s1.5"], w1)
            row["s1_whole_ratio"] = {k: ratio(m1s[k], m1o[k], n_tok, idx) for k in ("mad", "k3")}
            meas = (f"; S1 measured mad {rtxt(row['s1_whole_ratio']['mad'])}, "
                    f"k3 {rtxt(row['s1_whole_ratio']['k3'])}")
        out(f"  QuRL's account for the whole model (an s-fold cut of the Q/K/V part, errors adding per token): "
            f"mad {rtxt(row['qurl_whole_reference']['mad'])}, k3 {rtxt(row['qurl_whole_reference']['k3'])}{meas}")
    row["reproduction"] = {}
    for k, fk in (("none_orig", "none_orig_shuffled"), ("int8-w8a8_orig", "int8-w8a8_orig_shuffled")):
        a = runs.get(k)
        b = load_run(os.path.join(s1d, f"score_{k}.json"), lengths)[0]
        f = load_run(os.path.join(s1d, f"score_{fk}.json"), lengths)[0]
        if a is None or b is None or f is None:
            out(f"  reproduction of S1, {k}: files missing")
            continue
        c, floor = tokcmp(a, b), tokcmp(b, f)["mean_abs"]
        v = "reproduced" if c["mean_abs"] <= floor else "not reproduced"
        row["reproduction"][k] = {"cmp": c, "floor": floor, "verdict": v}
        out(f"  reproduction of S1, {k}: {ctxt(c)}; S1's shuffled floor {floor:.2e} -> {v}")
    return row


def run(root, s1_root, models, draws, n_boot, registered, out_path, json_path):
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out("QKV: does UAQ reduce the mismatch of INT8 W8A8 rollouts on Q/K/V only? (registered analysis, README.md)")
    out(f"qkv_analysis.py SHA-256 {sha256_file(os.path.abspath(__file__))}")
    out(f"results: {root}\nS1 results: {s1_root}")
    out(f"draws {', '.join(f'{s:g}' for s in draws)}; bootstrap {n_boot} resamples, default_rng(0); s = {S:g}")
    if not registered:
        out("NOT THE REGISTERED ANALYSIS: models, draws or bootstrap size differ from the registration")
    rows = [analyze_model(t, lab, root, s1_root, draws, n_boot, registered, out) for t, lab in models]

    out("\n== Summary (registered verdicts; f = share of the s-fold reduction)")
    hdr = "{:<18} {:<10} {:<23} {:<28} {:<28} {:<34}"
    out(hdr.format("model", "status", "s = 2", "R_mad [95% CI] f", "R_k3 [95% CI] f", "draws (mad): R(1.5); draws' mean"))
    prim = []
    for r in rows:
        rm, rk = r.get("ratios", {}).get("mad"), r.get("ratios", {}).get("k3")
        dm = r.get("draws", {}).get("mad", {})
        prim.append(rm["verdict"] if rm and r["status"] == "valid" else None)
        out(hdr.format(r["tag"], r["status"], r.get("s2", {}).get("verdict", "-"),
                       f"{rtxt(rm)} {rm['f']:+.2f}" if rm else "-", f"{rtxt(rk)} {rk['f']:+.2f}" if rk else "-",
                       f"{dm.get('verdict', '-')}; {dm.get('location', '-')}"))
        if rm:
            out(hdr.format("", "", "", "  -> " + rm["verdict"], "  -> " + rk["verdict"], ""))
    for r in rows:
        if r.get("share"):
            out(f"{r['tag']:<18} share of the whole-model mismatch: mad {rtxt(r['share']['mad'])}, k3 "
                f"{rtxt(r['share']['k3'])}; QuRL's whole-model reference: mad "
                f"{rtxt(r['qurl_whole_reference']['mad'])}"
                + (f"; S1 measured {rtxt(r['s1_whole_ratio']['mad'])}" if r.get("s1_whole_ratio") else ""))
    verdict = overall(prim) if registered else "not judged (non-registered settings)"
    out(f"\nOverall (primary, registered rule): {verdict}")
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    if json_path:
        with open(json_path, "w") as f:
            json.dump({"registered": registered, "overall": verdict, "models": rows}, f, indent=1)
    return rows, verdict


# -------------------------------------------------------------------------------------------------- self-test
def _write(path, lp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"logprobs": [list(map(float, x)) for x in lp]}, f)


def _synth(root, s1_root, tag, c, s2_mode, draw_c, seed, layer_ok=True, quantized=True, drop=None, bad_draw=None):
    """A synthetic model: Q/K/V-only errors e at the original, c * e at s = 1.5 (so R_mad = c exactly), the whole
    model 3 * e (share 1/3, QuRL's whole-model reference 8/9), draws with errors draw_c[j] * e."""
    rng = np.random.default_rng(seed)
    res, s1d = os.path.join(root, tag), os.path.join(s1_root, tag)
    lengths = rng.integers(40, 120, 150)
    pi_o = [np.log(rng.uniform(0.05, 1.0, n)) for n in lengths]
    e = [rng.laplace(0, 0.05, n) for n in lengths]
    shift = lambda: [p + rng.laplace(0, 0.01, len(p)) for p in pi_o]  # noqa: E731
    bump = lambda x: [v + (rng.random(len(v)) < 0.003) * 1e-3 for v in x]  # noqa: E731  (a few tokens move)
    pi_s = shift()
    q_o = [p + x for p, x in zip(pi_o, e)] if quantized else [p + 1e-5 for p in pi_o]
    rep, q2 = {"exact": (q_o, q_o), "exact_rep": (bump(q_o), None), "not_exact": (q_o, bump(q_o)),
               "masked": (bump(q_o), bump(q_o))}[s2_mode]
    q2 = rep if q2 is None else q2
    files = {"none_orig": pi_o, "none_s2": pi_o, "none_s1.5": pi_s, "int8-qkv_orig": q_o, "int8-qkv_s2": q2,
             "int8-qkv_orig_repeat": rep, "int8-qkv_s1.5": [p + c * x for p, x in zip(pi_s, e)],
             "int8-qkv_orig_shuffled": bump(q_o), "int8-w8a8_orig": [p + 3 * x for p, x in zip(pi_o, e)]}
    for k, v in files.items():
        if k != drop:
            _write(os.path.join(res, f"score_{k}.json"), v)
    os.makedirs(s1d, exist_ok=True)
    with open(os.path.join(s1d, "responses.json"), "w") as f:
        json.dump([{"prompt_ids": [1], "response_ids": [0] * int(n)} for n in lengths], f)
    with open(os.path.join(res, "responses.sha256"), "w") as f:
        f.write(sha256_file(os.path.join(s1d, "responses.json")) + "  responses.json\n")
    for k, v in {"none_orig": pi_o, "none_orig_shuffled": bump(pi_o), "int8-w8a8_orig": files["int8-w8a8_orig"],
                 "int8-w8a8_orig_shuffled": bump(files["int8-w8a8_orig"]), "none_s1.5": pi_s,
                 "int8-w8a8_s1.5": [p + 3 * x for p, x in zip(pi_s, e)]}.items():
        _write(os.path.join(s1d, f"score_{k}.json"), v)
    with open(os.path.join(res, "int8_qkv_check.txt"), "w") as f:
        for ck in QKV_CKPTS:
            ok = layer_ok or ck != "int8_qkv_s1.5"
            f.write(f"{'PASS' if ok else 'FAIL'} {ck}: vLLM 0.33.0 quantizes 24 of 24 qkv_proj ...\n")
    with open(os.path.join(res, "int8_qkv_codes.txt"), "w") as f:
        f.write("codes s=2 int8_qkv_s2: qkv_codes_changed 0 of 1000 (0.000000%); max_rel_scale_err 0.000e+00; "
                "norm_gains_not_s_gamma 0 of 24; other_tensors_differing 0 of 194; tensor_names_differing 0\n")
        f.write("codes s=1.5 int8_qkv_s1.5: qkv_codes_changed 57 of 1000 (5.700000%); max_rel_scale_err 3.436e-03; "
                "norm_gains_not_s_gamma 0 of 24; other_tensors_differing 0 of 194; tensor_names_differing 0\n")
    with open(os.path.join(res, "int8_qkv_same.txt"), "w") as f:
        f.write("same int8_qkv_orig vs int8_w8a8_orig: Q/K/V INT8 weights and scales bit-identical in 144 of 144 "
                "tensors\n")
    with open(os.path.join(res, "kernels.txt"), "w") as f:
        f.write("== score score_int8-qkv_orig.json\n  Selected CutlassInt8ScaledMMLinearKernel for "
                "CompressedTensorsW8A8Int8\n")
    dres = os.path.join(res, "draws")
    os.makedirs(dres, exist_ok=True)
    with open(os.path.join(dres, "int8_qkv_check.txt"), "w") as fc, \
            open(os.path.join(dres, "checkpoints.jsonl"), "w") as fj:
        for j, s in enumerate(REG_DRAWS):
            pj = shift()
            qj = [p + (1e-5 if j == bad_draw else draw_c[j] * x) for p, x in zip(pj, e)]
            _write(os.path.join(dres, f"score_none_s{s:g}.json"), pj)
            _write(os.path.join(dres, f"score_int8-qkv_s{s:g}.json"), qj)
            fc.write(f"PASS int8_qkv_s{s:g}: vLLM 0.33.0 ...\n")
            fj.write(json.dumps({"s": s, "int8_per_channel_codes_changed_frac": 0.047}) + "\n")


def self_test():
    load_frozen(os.path.join(HERE, "..", "h100", "analyze_s1.py"), os.path.join(HERE, "..", "rev", "x6_analysis.py"))
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("ok    " if cond else "FAIL  ") + msg)
        ok &= bool(cond)

    for lo, hi, m, want in ((0.95, 1.05, "mad", "no reduction"), (0.60, 0.80, "mad", "s-fold-like reduction"),
                            (0.85, 0.95, "mad", "partial"), (1.12, 1.20, "mad", "increase"),
                            (0.80, 0.833, "mad", "s-fold-like reduction"), (0.80, 0.834, "mad", "partial"),
                            (0.89, 1.01, "mad", "partial"), (0.81, 1.24, "k3", "no reduction"),
                            (0.40, 0.722, "k3", "s-fold-like reduction"), (0.70, 0.723, "k3", "partial")):
        check(band(lo, hi, m) == want, f"band({lo}, {hi}, {m}) = {want}")
    check(overall(["no reduction"] * 3) == "Theorem 1 supported over QuRL's account", "overall: Theorem 1")
    check(overall(["s-fold-like reduction"] * 3) == "QuRL's account supported", "overall: QuRL")
    check(overall(["no reduction", "partial", "no reduction"]).startswith("mixed"), "overall: mixed")
    check(overall(["no reduction", None, "no reduction"]).startswith("incomplete"), "overall: incomplete")

    tmp = tempfile.mkdtemp(prefix="qkv_selftest_")
    try:
        root, s1_root = os.path.join(tmp, "results"), os.path.join(tmp, "s1")
        near1 = list(np.linspace(0.96, 1.05, 10))
        sfold = [1 / s for s in REG_DRAWS]
        _synth(root, s1_root, "inv", 1.01, "exact", near1, 1, bad_draw=9)
        _synth(root, s1_root, "sfold", 1 / S, "not_exact", sfold, 2)
        _synth(root, s1_root, "part", 0.88, "masked", near1, 3)
        _synth(root, s1_root, "incr", 1.2, "exact_rep", near1, 4)
        _synth(root, s1_root, "noq", 1.0, "exact", near1, 5, quantized=False)
        _synth(root, s1_root, "nolayer", 1.0, "exact", near1, 6, layer_ok=False)
        _synth(root, s1_root, "inc", 1.0, "exact", near1, 7, drop="int8-qkv_orig_repeat")
        tags = [(t, t) for t in ("inv", "sfold", "part", "incr", "noq", "nolayer", "inc")]
        rows, _ = run(root, s1_root, tags, REG_DRAWS, 300, False, os.path.join(tmp, "report.txt"),
                      os.path.join(tmp, "summary.json"))
        r = {x["tag"]: x for x in rows}
        print()
        check(r["inv"]["status"] == "valid", "inv: valid")
        check(abs(r["inv"]["ratios"]["mad"]["r"] - 1.01) < 1e-9, f"inv: R_mad = 1.01 ({r['inv']['ratios']['mad']['r']})")
        check(r["inv"]["ratios"]["mad"]["verdict"] == "no reduction", "inv: mad no reduction")
        check(r["inv"]["ratios"]["k3"]["verdict"] == "no reduction", "inv: k3 no reduction")
        check(r["inv"]["s2"]["verdict"] == "exact", "inv: s = 2 exact")
        check(r["inv"]["draws"]["mad"]["n"] == 9, "inv: the draw that quantized nothing is dropped (n = 9)")
        check(r["inv"]["draws"]["mad"]["verdict"] == "consistent with re-rounding noise", "inv: draws consistent")
        check(r["inv"]["draws"]["mad"]["location"] == "no reduction", "inv: draws' mean no reduction")
        check(abs(r["inv"]["share"]["mad"]["r"] - 1 / 3) < 1e-9, "inv: share mad 1/3")
        check(abs(r["inv"]["qurl_whole_reference"]["mad"]["r"] - 8 / 9) < 1e-9, "inv: QuRL whole-model reference 8/9")
        check(all(v["verdict"] == "reproduced" for v in r["inv"]["reproduction"].values()), "inv: S1 reproduced")
        check(r["sfold"]["ratios"]["mad"]["verdict"] == "s-fold-like reduction", "sfold: mad s-fold-like")
        check(r["sfold"]["ratios"]["k3"]["verdict"] == "s-fold-like reduction", "sfold: k3 s-fold-like")
        check(abs(r["sfold"]["ratios"]["mad"]["f"] - 1) < 1e-9, "sfold: f = 1")
        check(r["sfold"]["s2"]["verdict"] == "not exact", "sfold: s = 2 not exact")
        check(r["sfold"]["draws"]["mad"]["location"] == "s-fold-like reduction", "sfold: draws' mean s-fold-like")
        check(r["part"]["ratios"]["mad"]["verdict"] == "partial", "part: partial")
        check(r["part"]["s2"]["verdict"] == "masked by run-to-run variation", "part: s = 2 masked")
        check(r["part"]["draws"]["mad"]["verdict"] in ("systematic", "borderline"), "part: 0.88 outside the draws")
        check(r["incr"]["ratios"]["mad"]["verdict"] == "increase", "incr: increase")
        check(r["incr"]["s2"]["verdict"] == "exact", "incr: s = 2 exact against the repeat")
        check(r["noq"]["status"] == "invalid", "noq: invalid (nothing quantized)")
        check(r["nolayer"]["status"] == "invalid", "nolayer: invalid (layer check)")
        check(r["inc"]["status"] == "incomplete", "inc: incomplete (a stage-A file missing)")
        check(os.path.isfile(os.path.join(tmp, "summary.json")), "summary JSON written")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nself-test " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--s1", default=os.path.join(HERE, "..", "h100", "results"))
    ap.add_argument("--s1-code", default=os.path.join(HERE, "..", "h100", "analyze_s1.py"))
    ap.add_argument("--x6-code", default=os.path.join(HERE, "..", "rev", "x6_analysis.py"))
    ap.add_argument("--out", help="report (default <results>/qkv_analysis.txt; '-' for stdout only)")
    ap.add_argument("--json", help="key numbers (default <results>/qkv_summary.json; '-' for none)")
    ap.add_argument("--boot", type=int, default=BOOT, help="smoke tests only")
    ap.add_argument("--models", nargs="+", help="smoke tests only: model tags instead of the registered ones")
    ap.add_argument("--draws", nargs="+", type=float, help="smoke tests only: draws instead of the registered ones")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    load_frozen(a.s1_code, a.x6_code)
    models = REG_MODELS if not a.models else tuple((m, dict(REG_MODELS).get(m, m)) for m in a.models)
    draws = REG_DRAWS if not a.draws else tuple(a.draws)
    registered = models == REG_MODELS and draws == REG_DRAWS and a.boot == BOOT
    out_path = None if a.out == "-" else (a.out or os.path.join(a.results, "qkv_analysis.txt"))
    json_path = None if a.json == "-" else (a.json or os.path.join(a.results, "qkv_summary.json"))
    run(os.path.abspath(a.results), os.path.abspath(a.s1), models, draws, a.boot, registered, out_path, json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
