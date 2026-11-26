"""QKV: build Q/K/V-only INT8 W8A8 checkpoints (QuRL's INT8 scheme on the layers UAQ rescales, the rest in BF16).

Usage (llm-compressor venv): python make_int8_qkv.py <out_root> <name>=<bf16_dir> [...]

Writes <out_root>/int8_qkv_<name> as compressed-tensors, built as S1's make_int8_w8a8.py builds its whole-model
checkpoints: the same llm-compressor recipe (targets "Linear", scheme "W8A8": INT8 weights with static symmetric
per-output-channel absmax scales, INT8 activations with dynamic symmetric per-token scales; data-free round to
nearest, no calibration set), each checkpoint quantized from its own weights. The only difference is the ignore list:
it names every linear layer except self_attn.q_proj, k_proj and v_proj (lm_head included), so those stay in BF16.

Checks, each fatal: 3 x num_hidden_layers Q/K/V projections found; after quantization exactly they carry a scheme;
the saved quantization config is S1's scheme; the saved INT8 tensors are exactly the Q/K/V weights, each with a
weight scale. A checkpoint is complete only once its qkv_build.json exists (written last).
Prints one JSON line per checkpoint.
"""
import glob
import json
import os
import re
import shutil
import sys

import torch
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

QKV = re.compile(r"(^|\.)self_attn\.[qkv]_proj$")
WEIGHTS = {"num_bits": 8, "type": "int", "strategy": "channel", "symmetric": True, "dynamic": False}
INPUTS = {"num_bits": 8, "type": "int", "strategy": "token", "symmetric": True, "dynamic": True}


def check(cond, msg):
    if not cond:
        raise SystemExit(f"make_int8_qkv.py: CHECK FAILED: {msg}")


def build(name, src, out_root):
    dst = os.path.join(out_root, f"int8_qkv_{name}")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(src)
    linear = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    qkv = sorted(n for n in linear if QKV.search(n))
    ignore = sorted(n for n in linear if not QKV.search(n))
    n_layers = model.config.num_hidden_layers
    check(len(qkv) == 3 * n_layers, f"{len(qkv)} Q/K/V projections for {n_layers} layers")
    check("lm_head" in ignore, "lm_head is not a separate linear module")
    numel = {n: m.weight.numel() for n, m in linear.items()}
    body = [n for n in linear if n != "lm_head"]

    oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="W8A8", ignore=ignore))
    quantized = sorted(n for n, m in model.named_modules() if getattr(m, "quantization_scheme", None) is not None)
    check(quantized == qkv, f"quantized modules differ from the Q/K/V projections: {sorted(set(quantized) ^ set(qkv))[:6]}")

    model.save_pretrained(dst, save_compressed=True)
    tok.save_pretrained(dst)

    qc = json.load(open(os.path.join(dst, "config.json")))["quantization_config"]
    groups = list(qc["config_groups"].values())
    check(len(groups) == 1, f"{len(groups)} config groups")
    for key, want in (("weights", WEIGHTS), ("input_activations", INPUTS)):
        got = groups[0].get(key) or {}
        check(all(got.get(k) == v for k, v in want.items()), f"{key} scheme {got} is not S1's {want}")
    check(set(ignore) <= set(qc.get("ignore", [])), "saved ignore list misses some non-Q/K/V linear layers")

    dtypes = {}
    for f in sorted(glob.glob(os.path.join(dst, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                dtypes[k] = h.get_slice(k).get_dtype()
    int8 = sorted(k for k, d in dtypes.items() if d in ("I8", "int8"))
    check(int8 == sorted(f"{n}.weight" for n in qkv), f"INT8 tensors are not exactly the Q/K/V weights: {int8[:4]}")
    check(all(f"{n}.weight_scale" in dtypes for n in qkv), "a Q/K/V weight has no weight_scale")

    summary = {"name": name, "dir": os.path.basename(os.path.normpath(dst)),
               "src": os.path.basename(os.path.normpath(src)), "num_hidden_layers": n_layers, "qkv_int8_tensors": len(int8),
               "linear_layers_bf16": len(ignore), "saved_ignore": len(qc.get("ignore", [])),
               "qkv_share_of_linear_weights": sum(numel[n] for n in qkv) / sum(numel[n] for n in body),
               "scheme": {"weights": WEIGHTS, "input_activations": INPUTS}}
    with open(os.path.join(dst, "qkv_build.json"), "w") as f:
        json.dump(summary, f)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    for spec in sys.argv[2:]:
        name, src = spec.split("=", 1)
        build(name, src, sys.argv[1])
