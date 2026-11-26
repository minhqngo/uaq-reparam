"""qurl.optim and qurl.verl.r5_optim against the as-run S3 and S4 optimizer plug-ins, bit for bit.

The plug-ins patch VeRL's FSDPEngine. Here VeRL is replaced by stand-ins: an FSDPEngine class to patch, a
build_optimizer that makes torch's AdamW from the param groups (as VeRL's does), and a fake engine holding a small
model whose parameter names are Qwen2's. Each run takes K AdamW steps on fixed gradients through the patched
_build_optimizer and optimizer_step; the weights after every step must be bit-identical:
  QURL_CLIP_NORM=fp32 against S3's plug-in, QURL_CLIP_NORM=fp64 (the default) against S4's,
for plain settings (s = 1), R5 at s = 1.5 and 2, R5 with the ordinary norm (QURL_CLIP=ordinary), and a binding and a
non-binding clip.
"""
from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch

import as_run

pytestmark = pytest.mark.as_run

NAMES = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
         "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
         "model.layers.0.input_layernorm.weight", "model.layers.0.mlp.up_proj.weight",
         "model.layers.1.self_attn.q_proj.weight", "model.layers.1.input_layernorm.weight", "lm_head.weight"]
SHAPES = {"weight": (8, 6)}


class Model(torch.nn.Module):
    """Parameters named like Qwen2's, created deterministically."""

    def __init__(self, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self._names = NAMES
        for i, name in enumerate(NAMES):
            shape = (6,) if name.endswith("layernorm.weight") else (8, 6)
            self.register_parameter(f"p{i}", torch.nn.Parameter(torch.randn(shape, generator=g)))

    def named_parameters(self, *a, **k):   # the plug-ins only see Qwen2-style names
        return [(n, getattr(self, f"p{i}")) for i, n in enumerate(self._names)]


class Cfg(dict):
    """An attribute dict, like the OmegaConf configs VeRL passes."""
    __getattr__ = dict.get


def fake_engine(model, clip_grad):
    eng = types.SimpleNamespace()
    eng.model_config = types.SimpleNamespace(model_type="language_model")
    eng.engine_config = types.SimpleNamespace(forward_only=False, use_orig_params=True)
    eng.optimizer_config = Cfg(lr=1e-3, weight_decay=0.01, clip_grad=clip_grad,
                               override_optimizer_config={"eps": 1e-8})
    return eng


def install_stubs(monkeypatch):
    """Stand-ins for the VeRL names the plug-ins import; returns the FSDPEngine class they patch."""
    engine_cls = type("FSDPEngine", (), {"_build_optimizer": lambda self, m: None, "optimizer_step": lambda self: None})

    def build_optimizer(groups, cfg):
        return torch.optim.AdamW(groups, betas=(0.9, 0.999))

    from qurl_test_support import loss_stubs   # qurl.verl's __init__ also imports the loss

    names = ["verl.workers", "verl.workers.config", "verl.workers.engine", "verl.workers.engine.fsdp"]
    as_run.stub_modules(monkeypatch, {**loss_stubs(), **{n: {} for n in names},
                                      "verl.workers.config.optimizer": {"build_optimizer": build_optimizer},
                                      "verl.workers.engine.fsdp.transformer_impl": {"FSDPEngine": engine_cls}})
    return engine_cls


def run_steps(load_plugin, monkeypatch, env, clip_grad, steps=4, seed=0):
    """Weights after each step, with the plug-in returned by load_plugin() patching a fresh stand-in FSDPEngine."""
    for k in ("QURL_OPT", "QURL_S", "QURL_CLIP", "QURL_CLIP_NORM"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    engine_cls = install_stubs(monkeypatch)
    load_plugin()
    model = Model(seed)
    eng = fake_engine(model, clip_grad)
    eng.optimizer = engine_cls._build_optimizer(eng, model)
    g = torch.Generator().manual_seed(seed + 1)
    out = []
    for _ in range(steps):
        for _, p in model.named_parameters():
            p.grad = torch.randn(p.shape, generator=g) * 3.0
        norm = engine_cls.optimizer_step(eng)
        out.append((float(norm), [p.detach().clone() for _, p in model.named_parameters()]))
    return out


def load_as_run(path):
    def go():
        as_run.load(path, f"as_run_{path.replace('/', '_')}")
    return go


def load_new():
    for name in [m for m in sys.modules if m == "qurl.verl.r5_optim"]:
        del sys.modules[name]
    importlib.import_module("qurl.verl.r5_optim")


SETTINGS = [
    {"QURL_OPT": "plain"},
    {"QURL_OPT": "r5", "QURL_S": "1.5"},
    {"QURL_OPT": "r5", "QURL_S": "2"},
    {"QURL_OPT": "r5", "QURL_S": "1.5", "QURL_CLIP": "ordinary"},
]


@pytest.mark.parametrize("clip_grad", [1.0, 1e6], ids=["binding", "loose"])
@pytest.mark.parametrize("env", SETTINGS, ids=["plain", "r5_s1.5", "r5_s2", "r5o"])
@pytest.mark.parametrize("which", ["s3", "s4"])
def test_optimizer_matches_as_run(which, env, clip_grad, monkeypatch):
    path = f"experiments/{which}/qurl_verl/r5_optim.py"
    norm = "fp32" if which == "s3" else "fp64"
    old = run_steps(load_as_run(path), monkeypatch, env, clip_grad)
    new = run_steps(load_new, monkeypatch, {**env, "QURL_CLIP_NORM": norm}, clip_grad)
    assert not torch.equal(old[0][1][0], old[-1][1][0]), "the steps must move the weights"
    for (n_old, w_old), (n_new, w_new) in zip(old, new):
        assert n_old == n_new
        assert all(torch.equal(a, b) for a, b in zip(w_old, w_new))


def test_norm_modes_agree_to_rounding(monkeypatch):
    """The two norms agree to rounding (they differ in the last bits, which is why the flag exists)."""
    a = run_steps(load_new, monkeypatch, {"QURL_OPT": "r5", "QURL_S": "1.5", "QURL_CLIP_NORM": "fp32"}, 1.0)
    b = run_steps(load_new, monkeypatch, {"QURL_OPT": "r5", "QURL_S": "1.5", "QURL_CLIP_NORM": "fp64"}, 1.0)
    assert all(abs(x[0] - y[0]) <= 1e-5 * abs(y[0]) for x, y in zip(a, b))
