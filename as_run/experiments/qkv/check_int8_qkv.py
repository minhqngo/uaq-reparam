"""QKV: check Q/K/V-only INT8 checkpoints before scoring them. No GPU and no model weights on the GPU are needed.

  python check_int8_qkv.py layers <ckpt_dir> [...]
      (S1's vLLM venv) Resolves every linear layer of the Qwen2 model with vLLM's own compressed-tensors code, as the
      model loader does: model.layers.<i>.self_attn.qkv_proj and .o_proj, .mlp.gate_up_proj and .down_proj, and
      lm_head, with vLLM's fused-module mapping for Qwen2. PASS only if every qkv_proj gets the INT8 W8A8 scheme with
      dynamic per-token activations (CompressedTensorsW8A8Int8, per-channel weights) and no other layer is quantized.
  python check_int8_qkv.py codes <orig_dir> <uaq_dir>=<s> [...]
      Compares the stored tensors of Q/K/V-only checkpoints built from UAQ checkpoints with the original's, exactly
      (S1's compare_int8_codes.py prints rounded percentages): Q/K/V INT8 codes changed; Q/K/V weight scales against
      scale / s; input-norm gains against BF16(s * gamma), as make_uaq_checkpoints.py stores them; all other tensors.
      Theorem 1 at s = 2: no code changed, scales exactly halved, gains exact, everything else identical.
  python check_int8_qkv.py same <qkv_ckpt> <whole_model_ckpt>
      Whether the Q/K/V INT8 weights and weight scales of a Q/K/V-only checkpoint are bit-identical to those of S1's
      whole-model INT8 checkpoint of the same BF16 model, i.e. the same quantizer restricted to Q/K/V.
Exit status 1 if any `layers` check fails.
"""
import glob
import json
import os
import re
import sys

QKV_W = re.compile(r"self_attn\.[qkv]_proj\.weight$")
QKV_S = re.compile(r"self_attn\.[qkv]_proj\.weight_scale$")
NORM = re.compile(r"input_layernorm\.weight$")


def layers(ckpts):
    import vllm
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    try:
        from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
        fused, src = dict(Qwen2ForCausalLM.packed_modules_mapping), "vllm.model_executor.models.qwen2"
    except Exception as e:  # noqa: BLE001 - fall back to the mapping vLLM 0.33 uses for Qwen2
        fused, src = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}, \
            f"literal (import failed: {type(e).__name__})"
    ok_all = True
    for ckpt in ckpts:
        cfg_json = json.load(open(os.path.join(ckpt, "config.json")))
        cfg = CompressedTensorsConfig.from_config(cfg_json["quantization_config"])
        cfg.packed_modules_mapping = fused
        n = cfg_json["num_hidden_layers"]
        kinds = [("self_attn.qkv_proj", "QKVParallelLinear", True), ("self_attn.o_proj", "RowParallelLinear", False),
                 ("mlp.gate_up_proj", "MergedColumnParallelLinear", False), ("mlp.down_proj", "RowParallelLinear", False)]
        prefixes = [(f"model.layers.{i}.{k}", cls, want) for i in range(n) for k, cls, want in kinds]
        prefixes.append(("lm_head", "ParallelLMHead", False))
        n_qkv_ok, wrong, schemes = 0, [], set()
        for prefix, cls, want in prefixes:
            layer = type(cls, (object,), {})()          # vLLM matches module targets by class name only
            d = cfg.get_scheme_dict(layer, layer_name=prefix)
            quantized = d is not None and d.get("weights") is not None
            if quantized != want:
                wrong.append(prefix)
                continue
            if want:
                w, a = d["weights"], d.get("input_activations")
                good = (w.num_bits == 8 and str(w.type).endswith("int") and str(w.strategy).endswith("channel")
                        and w.symmetric and not w.dynamic and a is not None and a.num_bits == 8
                        and str(a.type).endswith("int") and str(a.strategy).endswith("token") and a.symmetric
                        and a.dynamic)
                try:
                    schemes.add(type(cfg._get_scheme_from_parts(weight_quant=w, input_quant=a,
                                                                 output_quant=d.get("output_activations"),
                                                                 format=d.get("format"), layer_name=prefix)).__name__)
                except Exception as e:  # noqa: BLE001
                    schemes.add(f"unresolved ({type(e).__name__})")
                if good:
                    n_qkv_ok += 1
                else:
                    wrong.append(prefix)
        ok = not wrong and n_qkv_ok == n and schemes == {"CompressedTensorsW8A8Int8"}
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(os.path.normpath(ckpt))}: vLLM {vllm.__version__} "
              f"quantizes {n_qkv_ok} of {n} qkv_proj with INT8 W8A8 (per-channel weights, dynamic per-token "
              f"activations; scheme {', '.join(sorted(schemes)) or '-'}); other layers quantized or wrong: "
              f"{len(wrong)}{' ' + ', '.join(wrong[:4]) if wrong else ''} (o_proj, gate_up_proj, down_proj and "
              f"lm_head stay BF16; fused mapping from {src})", flush=True)
    return 0 if ok_all else 1


def tensors(d):
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h = safe_open(f, "pt")
        for k in h.keys():
            out[k] = h
    return out


def codes(orig, specs):
    import torch
    a = tensors(orig)
    for spec in specs:
        path, s = spec.rsplit("=", 1)
        s = float(s)
        b = tensors(path)
        n_codes = changed = n_norm = norm_bad = n_other = other_bad = 0
        scale_err = 0.0
        missing = sorted(set(a) ^ set(b))
        for k in sorted(set(a) & set(b)):
            x, y = a[k].get_tensor(k), b[k].get_tensor(k)
            if QKV_W.search(k):
                n_codes += x.numel()
                changed += int((x != y).sum())
            elif QKV_S.search(k):
                xs, ys = x.double(), y.double()
                scale_err = max(scale_err, float(((xs / s - ys).abs() / xs.abs()).max()))
            elif NORM.search(k):
                n_norm += 1
                norm_bad += int(not torch.equal((x.float() * s).to(x.dtype), y))
            else:
                n_other += 1
                other_bad += int(not torch.equal(x, y))
        name = os.path.basename(os.path.normpath(path))
        print(f"codes s={s:g} {name}: qkv_codes_changed {changed} of {n_codes} ({100 * changed / max(n_codes, 1):.6f}%); "
              f"max_rel_scale_err {scale_err:.3e}; norm_gains_not_s_gamma {norm_bad} of {n_norm}; "
              f"other_tensors_differing {other_bad} of {n_other}; tensor_names_differing {len(missing)}", flush=True)
    return 0


def same(qkv_ckpt, whole):
    import torch
    a, b = tensors(qkv_ckpt), tensors(whole)
    keys = sorted(k for k in a if QKV_W.search(k) or QKV_S.search(k))
    differ = [k for k in keys if k not in b or not torch.equal(a[k].get_tensor(k), b[k].get_tensor(k))]
    print(f"same {os.path.basename(os.path.normpath(qkv_ckpt))} vs {os.path.basename(os.path.normpath(whole))}: "
          f"Q/K/V INT8 weights and scales bit-identical in {len(keys) - len(differ)} of {len(keys)} tensors"
          f"{' (differ: ' + ', '.join(differ[:3]) + ')' if differ else ''}", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("layers", "codes", "same"):
        raise SystemExit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    sys.exit(layers(args) if cmd == "layers" else codes(args[0], args[1:]) if cmd == "codes" else same(*args))
