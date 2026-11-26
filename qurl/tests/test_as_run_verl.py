"""qurl.verl and qurl.int8_w8a8 against the as-run VeRL extensions of S3 and S4, bit for bit.

  - The INT8 W8A8 config and vLLM's hf_overrides: the same bytes as the launch scripts' one-liners built.
  - The loss (qurl.verl.acr, now on qurl.loss): loss, gradient and metrics equal to S3's and S4's acr.py.
  - The worker extension (qurl.verl.int8_rollout) on a fake vLLM model: over three syncs, streamed in two buckets per
    sync as VeRL sends them, the INT8 codes and scales, the tensors forwarded to VeRL's load path, the log lines and
    the dumps equal S3's extension (QURL_REFIT_S3_COMPAT=1) and S4's (default). S4's per-sync E3 log needs CUDA in the
    as-run code; it is compared on a GPU only.
"""
from __future__ import annotations

import importlib
import json
import sys

import pytest
import torch

import as_run
from qurl_test_support import load_original_acr, loss_stubs, vllm_extension_stubs

pytestmark = pytest.mark.as_run

S3_PKG = "experiments/s3/qurl_verl"
S4_PKG = "experiments/s4/qurl_verl"


# ---- config and overrides ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pkg", [S3_PKG, S4_PKG])
def test_config_bytes(pkg):
    from qurl.int8_w8a8 import CONFIG_PATH

    assert CONFIG_PATH.read_bytes() == as_run.read_bytes(f"{pkg}/int8_w8a8_config.json")


def test_hf_overrides_match_the_launch_scripts():
    from qurl.int8_w8a8 import hf_overrides

    cfg = json.loads(as_run.read(f"{S3_PKG}/int8_w8a8_config.json"))
    s3 = json.dumps({"quantization_config": cfg}, separators=(",", ":"))                        # S3's pilot.sh
    s4 = json.dumps({"quantization_config": cfg, "max_position_embeddings": 32768}, separators=(",", ":"))   # run.sh
    s4_bf16 = json.dumps({"max_position_embeddings": 32768}, separators=(",", ":"))             # run.sh, BF16 arms
    assert hf_overrides() == s3
    assert hf_overrides(32768) == s4
    assert hf_overrides(32768, quantized=False) == s4_bf16


def test_linear_pattern_matches_both_originals(monkeypatch):
    from qurl.int8_w8a8 import FUSED, LINEAR

    projs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    names = [f"model.layers.{i}.{p}.weight" for i in (0, 7, 27) for p in projs]
    names += ["model.layers.0.input_layernorm.weight", "model.embed_tokens.weight", "lm_head.weight",
              "model.layers.0.self_attn.q_proj.bias"]
    for pkg in (S3_PKG, S4_PKG):
        with monkeypatch.context() as m:
            as_run.stub_modules(m, vllm_extension_stubs())
            orig = as_run.load(f"{pkg}/int8_rollout.py", "orig_int8")
        for n in names:
            a, b = orig._LINEAR.match(n), LINEAR.match(n)
            assert (a is None) == (b is None)
            if a:
                assert (a["prefix"], a["block"], a["proj"]) == (b["prefix"], b["block"], b["proj"])
        assert orig._FUSED == FUSED


# ---- loss -------------------------------------------------------------------------------------------------------------
class LossCfg(dict):
    __getattr__ = dict.get


def loss_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (6, 40)
    old = -torch.rand(shape, generator=g, dtype=torch.float64).float() * 3
    new = (old + 0.3 * torch.randn(shape, generator=g)).requires_grad_(True)
    adv = torch.randn(shape, generator=g)
    rho = torch.exp(0.8 * torch.randn(shape, generator=g))          # some above C = 2: truncated tokens
    mask = (torch.rand(shape, generator=g) > 0.15).float()
    rho = rho * mask
    cfg = LossCfg(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, clip_ratio_c=3.0,
                  global_batch_info={"dp_size": 1, "batch_num_tokens": mask.sum()})
    return old, new, adv, rho, mask, cfg


def run_loss(fn, seed):
    old, new, adv, rho, mask, cfg = loss_inputs(seed)
    loss, metrics = fn(old, new, adv, mask, "token-mean", cfg, rho)
    loss.backward()
    return loss.detach(), new.grad.clone(), metrics


def load_new_acr(monkeypatch):
    as_run.stub_modules(monkeypatch, loss_stubs())
    for name in ("qurl.verl.acr",):
        sys.modules.pop(name, None)
    return importlib.import_module("qurl.verl.acr")


@pytest.mark.parametrize("pkg", [S3_PKG, S4_PKG])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loss_matches_as_run(pkg, seed, monkeypatch):
    monkeypatch.setenv("QURL_TIS_C", "2.0")
    orig = load_original_acr(monkeypatch, f"{pkg}/acr.py")
    new = load_new_acr(monkeypatch)
    l0, g0, m0 = run_loss(orig.compute_policy_loss_qurl_acr, seed)
    l1, g1, m1 = run_loss(new.compute_policy_loss_qurl_acr, seed)
    assert torch.equal(l0, l1) and torch.equal(g0, g1) and m0 == m1


# ---- worker extension -------------------------------------------------------------------------------------------------
H, KV, FF, LAYERS = 8, 4, 12, 3
WIDTHS = {"qkv_proj": [H, KV, KV], "o_proj": [H], "gate_up_proj": [FF, FF], "down_proj": [H]}
IN = {"qkv_proj": H, "o_proj": H, "gate_up_proj": H, "down_proj": FF}


class Int8Layer(torch.nn.Module):
    """vLLM 0.24's compressed-tensors INT8 layer as the refit sees it: an [in, out] view of [out, in] codes."""

    def __init__(self, fused):
        super().__init__()
        self.logical_widths = WIDTHS[fused]
        self.codes = torch.zeros(sum(self.logical_widths), IN[fused], dtype=torch.int8)
        self.weight = torch.nn.Parameter(self.codes.t(), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.zeros(sum(self.logical_widths), 1), requires_grad=False)
        self.scheme = type("Scheme", (), {"kernel": type("CutlassInt8ScaledMMLinearKernel", (), {})()})()


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for _ in range(LAYERS):
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.self_attn.qkv_proj = Int8Layer("qkv_proj")
            layer.self_attn.o_proj = Int8Layer("o_proj")
            layer.mlp.gate_up_proj = Int8Layer("gate_up_proj")
            layer.mlp.down_proj = Int8Layer("down_proj")
            self.model.layers.append(layer)


def make_base():
    class Base:
        def _update_weights(self, weights, peft_config=None, base_sync_done=None):
            self.forwarded.append([(n, t.clone()) for n, t in weights])
    return Base


def weight_stream(sync, seed=0):
    """One sync's tensors in model order, as two buckets; the weights drift a little from sync to sync."""
    g = torch.Generator().manual_seed(seed)
    shapes = [("model.embed_tokens.weight", (16, H))]
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        shapes += [(p + "input_layernorm.weight", (H,)), (p + "self_attn.q_proj.weight", (H, H)),
                   (p + "self_attn.k_proj.weight", (KV, H)), (p + "self_attn.v_proj.weight", (KV, H)),
                   (p + "self_attn.o_proj.weight", (H, H)), (p + "post_attention_layernorm.weight", (H,)),
                   (p + "mlp.gate_proj.weight", (FF, H)), (p + "mlp.up_proj.weight", (FF, H)),
                   (p + "mlp.down_proj.weight", (H, FF))]
    shapes += [("model.norm.weight", (H,)), ("lm_head.weight", (16, H))]
    tensors = []
    for name, shape in shapes:
        base = torch.randn(shape, generator=g)
        drift = torch.randn(shape, generator=g) * 0.003 * sync
        tensors.append((name, (base + drift).to(torch.bfloat16)))
    half = len(tensors) // 2
    return [tensors[:half], tensors[half:]]


def run_extension(module, monkeypatch, capsys, env, syncs=3):
    """Drive an extension class through `syncs` syncs; returns codes, scales, forwarded tensors and stdout per sync."""
    ext = module.QuRLWorkerExtension()
    ext.model_runner = type("Runner", (), {})()
    ext.model_runner.model = FakeModel()
    ext.forwarded = []
    out = []
    for k in range(1, syncs + 1):
        capsys.readouterr()
        for bucket in weight_stream(k):
            ext._update_weights(bucket, None, True)
        layers = [m for n, m in ext.model_runner.model.named_modules() if isinstance(m, Int8Layer)]
        out.append({"codes": [m.codes.clone() for m in layers], "scales": [m.weight_scale.detach().clone() for m in layers],
                    "stdout": capsys.readouterr().out})
    return out, ext.forwarded


def load_extension(monkeypatch, path=None, env=None):
    for k in ("QURL_REFIT_S3_COMPAT", "QURL_E3_PATH", "QURL_INT8_DUMP_DIR", "QURL_RUN_ATTEMPT", "QURL_START_STEP"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    # qurl.verl's __init__ also imports the loss, so its VeRL names are stubbed too
    as_run.stub_modules(monkeypatch, {**loss_stubs(), **vllm_extension_stubs(make_base())})
    if path:
        return as_run.load(path, "orig_int8_rollout")
    sys.modules.pop("qurl.verl.int8_rollout", None)
    return importlib.import_module("qurl.verl.int8_rollout")


def compare(a, b, fwd_a, fwd_b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert all(torch.equal(c, d) for c, d in zip(x["codes"], y["codes"]))
        assert all(torch.equal(c, d) for c, d in zip(x["scales"], y["scales"]))
        assert x["stdout"] == y["stdout"]
    assert len(fwd_a) == len(fwd_b)
    for p, q in zip(fwd_a, fwd_b):
        assert [n for n, _ in p] == [n for n, _ in q]
        assert all(torch.equal(s, t) for (_, s), (_, t) in zip(p, q))


def dumps(path):
    return {f.name: torch.load(f) for f in sorted(path.glob("*.pt"))}


def same_dumps(a, b):
    assert sorted(a) == sorted(b) and a
    for k in a:
        assert a[k]["module"] == b[k]["module"] and a[k]["logical_widths"] == b[k]["logical_widths"]
        assert torch.equal(a[k]["codes"], b[k]["codes"]) and torch.equal(a[k]["scale"], b[k]["scale"])


def test_s3_compat_matches_s3(monkeypatch, capsys, tmp_path):
    env_old = {"QURL_INT8_DUMP_DIR": str(tmp_path / "old")}
    env_new = {"QURL_INT8_DUMP_DIR": str(tmp_path / "new"), "QURL_REFIT_S3_COMPAT": "1"}
    old, fwd_old = run_extension(load_extension(monkeypatch, f"{S3_PKG}/int8_rollout.py", env_old),
                                 monkeypatch, capsys, env_old)
    new, fwd_new = run_extension(load_extension(monkeypatch, None, env_new), monkeypatch, capsys, env_new)
    compare(old, new, fwd_old, fwd_new)
    assert "[qurl int8 refit] sync 1: " in old[0]["stdout"]          # S3's per-bucket line
    same_dumps(dumps(tmp_path / "old"), dumps(tmp_path / "new"))


def test_default_matches_s4(monkeypatch, capsys, tmp_path):
    env_old = {"QURL_INT8_DUMP_DIR": str(tmp_path / "old"), "QURL_RUN_ATTEMPT": "7"}
    env_new = {"QURL_INT8_DUMP_DIR": str(tmp_path / "new"), "QURL_RUN_ATTEMPT": "7"}
    old, fwd_old = run_extension(load_extension(monkeypatch, f"{S4_PKG}/int8_rollout.py", env_old),
                                 monkeypatch, capsys, env_old)
    new, fwd_new = run_extension(load_extension(monkeypatch, None, env_new), monkeypatch, capsys, env_new)
    compare(old, new, fwd_old, fwd_new)
    assert "linear weights re-quantized to INT8" in old[0]["stdout"] and " pid " in old[0]["stdout"]   # S4's line
    same_dumps(dumps(tmp_path / "old"), dumps(tmp_path / "new"))
    assert sorted(p.name for p in (tmp_path / "old").glob("claim.*")) == \
           sorted(p.name for p in (tmp_path / "new").glob("claim.*")) == ["claim.7"]


def test_codes_equal_an_independent_quantization(monkeypatch, capsys):
    """Whatever the mode, the refitted codes are qurl.quant's quantization of the synced weights."""
    from qurl.quant import quantize_rows

    new = load_extension(monkeypatch, None, {})
    out, _ = run_extension(new, monkeypatch, capsys, {}, syncs=1)
    stream = dict(t for bucket in weight_stream(1) for t in bucket)
    q = stream["model.layers.0.self_attn.k_proj.weight"]
    codes, scale = quantize_rows(q)
    assert torch.equal(out[0]["codes"][0][H:H + KV], codes)         # layer 0's qkv_proj rows of k_proj
    assert torch.equal(out[0]["scales"][0][H:H + KV], scale)


def test_e3_log_on_cpu(monkeypatch, capsys, tmp_path):
    """The new extension's per-sync log runs on the CPU and its flip shares are the codes' actual changes."""
    log = tmp_path / "e3.jsonl"
    new = load_extension(monkeypatch, None, {"QURL_E3_PATH": str(log)})
    out, _ = run_extension(new, monkeypatch, capsys, {}, syncs=3)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["sync"] for r in recs] == [1, 2, 3]
    assert recs[0]["flip"]["q_proj"] == [None] * LAYERS                # no history at the first sync
    changed = (out[1]["codes"][0][:H] != out[0]["codes"][0][:H]).float().mean().item()   # layer 0's q_proj rows
    assert recs[1]["flip"]["q_proj"][0] == pytest.approx(changed, abs=1e-12)
    assert recs[1]["pred"]["observed_all_rows"]["q_proj"][0] == pytest.approx(changed, abs=1e-12)


@pytest.mark.gpu
def test_e3_log_matches_s4_on_gpu(monkeypatch, capsys, tmp_path):
    """S4's E3 log, compared field by field (except the time stamp), on CUDA tensors."""
    pytest.skip("run on the H100 by experiments/common/smoke_h100.sh (needs the CUDA harness)")
