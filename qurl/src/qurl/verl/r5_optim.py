"""Theorem 2(b)-(c)'s per-group optimizer settings and clipping rule (c) in VeRL v0.9.1's FSDP2 actor (arm R5).

The arithmetic is in qurl.optim; this module installs it in VeRL by patching FSDPEngine._build_optimizer and
FSDPEngine.optimizer_step. It is imported in the training workers through
actor_rollout_ref.model.external_lib=qurl.verl, with qurl/src on PYTHONPATH (experiments/common/env.sh).

Environment variables, read in the training workers:
  QURL_OPT=r5     Theorem 2(b)-(c) settings for s = QURL_S (default 1.5), without UAQ:
                    q/k/v_proj.weight (W):   lr s*eta,  Adam eps eps/s,  weight decay wd/s
                    input_layernorm.weight:  lr eta/s,  Adam eps s*eps,  weight decay s*wd
                    everything else:         lr eta,    eps,             wd
                  and the global clip norm computed in UAQ coordinates, i.e. on (s*g_W, g_gamma/s, g_rest).
  QURL_OPT=plain  the same code path with s = 1: plain settings, ordinary global-norm clipping computed here. Used by
                  the arms R5 is compared with (R3, R4, R6), so that every arm runs identical clipping arithmetic.
  QURL_CLIP=ordinary   R5's groups with the ordinary norm (control R5o; experiments/common/r5_check.py only).
  QURL_CLIP_NORM=fp32  S3's clip norm (one GPU); fp64 (default) is S4's, reduced over the FSDP shard group. Each
                       experiment sets the one it ran with (qurl.optim explains the difference).
  unset           VeRL's own optimizer and clip.
A learning-rate schedule (S4 warms up over 10 steps) multiplies every group's rate by the same factor, so the ratios
between groups, and Theorem 2, hold at every step.

Only the actor is affected: an engine whose model_config.model_type is "language_model" and which has an optimizer.
The critic ("value_model") and the forward-only reference keep VeRL's code. Per-parameter groups need the original
parameters, so the actor must run FSDP2 (actor_rollout_ref.actor.strategy=fsdp2).

Exactness at s = 2: with QURL_OPT=plain on the UAQ checkpoint (R4) and QURL_OPT=r5 on the original checkpoint (R5),
actor steps on the same batch must give bit-identical weights after mapping R4's back (W = s*W', gamma = gamma'/s),
on any number of ranks. experiments/common/r5_check.py tests exactly that.
"""
import os

from qurl.optim import NORMS, clip_and_step, clip_factors, param_groups


def settings():
    """(mode, s) from the environment, or None when the plug-in optimizer is off."""
    mode = os.environ.get("QURL_OPT")
    if not mode:
        return None
    if mode not in ("plain", "r5"):
        raise ValueError(f"QURL_OPT must be 'plain' or 'r5', got {mode!r}")
    return mode, (float(os.environ.get("QURL_S", "1.5")) if mode == "r5" else 1.0)


def clip_norm() -> str:
    norm = os.environ.get("QURL_CLIP_NORM", "fp64")
    if norm not in NORMS:
        raise ValueError(f"QURL_CLIP_NORM must be one of {NORMS}, got {norm!r}")
    return norm


def _is_actor(engine) -> bool:
    return (getattr(engine.model_config, "model_type", None) == "language_model"
            and not engine.engine_config.forward_only)


def _rank0() -> bool:
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _patch():
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from verl.workers.config.optimizer import build_optimizer
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    if getattr(FSDPEngine, "_qurl_patched", False):
        return
    original_build = FSDPEngine._build_optimizer
    original_step = FSDPEngine.optimizer_step

    def _build_optimizer(self, module):
        st = settings()
        if st is None or not _is_actor(self):
            return original_build(self, module)
        mode, s = st
        if isinstance(module, FSDP):
            raise RuntimeError("QURL_OPT needs the FSDP2 actor (actor_rollout_ref.actor.strategy=fsdp2)")
        norm = clip_norm()
        import torch.distributed as dist

        ws = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if norm == "fp32" and ws > 1:
            raise RuntimeError("QURL_CLIP_NORM=fp32 (S3's clip norm) assumes a single data-parallel rank")
        cfg = self.optimizer_config
        eps = float((cfg.override_optimizer_config or {}).get("eps", 1e-8))
        named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        groups, sizes = param_groups(named, cfg.lr, eps, cfg.weight_decay, s)
        # QURL_CLIP=ordinary drops rule (c) (control arm R5o): per-group settings, but the ordinary norm.
        cs = 1.0 if os.environ.get("QURL_CLIP") == "ordinary" else s
        self._qurl_clip = clip_factors(named, cs)
        self._qurl_norm = norm
        optimizer = build_optimizer(groups, cfg)
        if _rank0():
            print(f"[qurl optimizer] mode {mode}, s {s}, {ws} rank(s): W {sizes['W']} tensors (lr {s * cfg.lr:.3g}, "
                  f"eps {eps / s:.3g}, wd {cfg.weight_decay / s:.3g}); gamma {sizes['gamma']} (lr {cfg.lr / s:.3g}, "
                  f"eps {s * eps:.3g}, wd {s * cfg.weight_decay:.3g}); rest {sizes['rest']} (lr {cfg.lr:.3g}, "
                  f"eps {eps:.3g}, wd {cfg.weight_decay:.3g}); clip {cfg.clip_grad} on the "
                  f"{'UAQ-coordinate' if cs != 1 else 'ordinary'} global norm ({norm})", flush=True)
        return optimizer

    def optimizer_step(self):
        clip = getattr(self, "_qurl_clip", None)
        if settings() is None or clip is None:
            return original_step(self)
        return clip_and_step(self.optimizer, clip, self.optimizer_config.clip_grad, self._qurl_norm)

    FSDPEngine._build_optimizer = _build_optimizer
    FSDPEngine.optimizer_step = optimizer_step
    FSDPEngine._qurl_patched = True


if settings() is not None:
    _patch()
