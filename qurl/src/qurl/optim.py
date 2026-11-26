"""Theorem 2(b)-(c)'s per-group optimizer settings and clipping rule (c), as plain functions.

Theorem 2 maps a UAQ run (W_{Q,K,V} / s, input-layernorm gain * s) to a run on the original weights with per-group
settings. For Adam-type optimizers:
    q/k/v_proj.weight (W):   learning rate s*eta,  Adam eps eps/s,  weight decay wd/s
    input_layernorm.weight:  learning rate eta/s,  Adam eps s*eps,  weight decay s*wd
    everything else:         learning rate eta,    eps,             wd
and, rule (c), the global gradient-clipping norm computed in UAQ coordinates, on (s*g_W, g_gamma/s, g_rest). With
s = 1 the same functions give plain settings and the ordinary global norm. qurl.verl.r5_optim installs them in
VeRL's FSDP2 actor (arm R5); r5_check and the CPU tests drive them directly.

Two clip-norm computations were run, and each must be reproduced bit for bit:
  norm="fp32"  S3 (one GPU): the FP32 norm of each gradient times its factor, stacked, then the FP32 norm of the stack.
               One data-parallel rank only.
  norm="fp64"  S4 (several GPUs): each rank adds the squares of its factor-weighted local shard norms in float64; the
               per-rank sums are all-gathered over the FSDP shard group and added in rank order, so every rank gets the
               same total, bit for bit. At s = 2 R4 and R5 get the same total (powers of two rescale exactly).
"""
from __future__ import annotations

import re

import torch

W_PATTERN = re.compile(r"self_attn\.(q|k|v)_proj\.weight$")
GAMMA_PATTERN = re.compile(r"input_layernorm\.weight$")
NORMS = ("fp32", "fp64")


def group_of(name: str) -> str:
    """Theorem 2's group of a parameter: "W" (Q/K/V weights), "gamma" (input-layernorm gain) or "rest"."""
    if W_PATTERN.search(name):
        return "W"
    if GAMMA_PATTERN.search(name):
        return "gamma"
    return "rest"


def param_groups(named, lr: float, eps: float, wd: float, s: float):
    """Theorem 2(b)'s optimizer groups for scale s ("rest" first: VeRL logs param_groups[0]'s rate as actor/lr).

    Returns (groups, sizes): the torch optimizer's param groups and the number of tensors in each group.
    """
    by = {"W": [], "gamma": [], "rest": []}
    for n, p in named:
        by[group_of(n)].append(p)
    if not by["W"] or not by["gamma"]:
        raise RuntimeError("QURL_OPT: no q/k/v_proj or input_layernorm parameters found")
    groups = [
        dict(params=by["rest"], lr=lr, eps=eps, weight_decay=wd),
        dict(params=by["W"], lr=s * lr, eps=eps / s, weight_decay=wd / s),
        dict(params=by["gamma"], lr=lr / s, eps=s * eps, weight_decay=s * wd),
    ]
    return groups, {k: len(v) for k, v in by.items()}


def clip_factors(named, s: float):
    """(parameter, factor) in parameter order: the clip norm is that of (s*g_W, g_gamma/s, g_rest); s = 1: ordinary."""
    return [(p, s if group_of(n) == "W" else 1.0 / s if group_of(n) == "gamma" else 1.0) for n, p in named]


def _local(t):
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


def _shard_group(g):
    """The process group a gradient is sharded over, or None for a plain (unsharded) tensor."""
    from torch.distributed.tensor import DTensor

    if not isinstance(g, DTensor):
        return None
    shard = [d for d, pl in enumerate(g.placements) if pl.is_shard()]
    odd = [pl for pl in g.placements if not (pl.is_shard() or pl.is_replicate())]
    if len(shard) != 1 or odd:
        raise RuntimeError(f"QURL_OPT: gradient placements {g.placements} are not supported; expected one Shard "
                           f"dimension (FSDP2) and Replicate on any other mesh dimension")
    return g.device_mesh.get_group(mesh_dim=shard[0])


def _multi_rank() -> bool:
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _total_norm_fp32(clip):
    """S3's clip norm: FP32 norms of the (local, whole on one rank) gradients times their factors, then their norm."""
    if _multi_rank():
        raise RuntimeError("QURL_CLIP_NORM=fp32 (S3's clip norm) assumes a single data-parallel rank")
    grads = [(p.grad, f) for p, f in clip if p.grad is not None]
    if not grads:
        return None
    norms = torch.stack([torch.linalg.vector_norm(_local(g).float()) * f for g, f in grads])
    return torch.linalg.vector_norm(norms)


def _total_norm_fp64(clip):
    """S4's clip norm: float64 sums of squared local shard norms, all-gathered and added in rank order."""
    import torch.distributed as dist

    multi = _multi_rank()
    sq, group = None, None
    for p, f in clip:
        g = p.grad
        if g is None:
            continue
        grp = _shard_group(g)
        if grp is None:
            if multi:
                raise RuntimeError("QURL_OPT: a gradient that is not an FSDP2 DTensor on several ranks; its norm "
                                   "would be counted once per rank")
            local = g
        else:
            if group is None:
                group = grp
            elif grp is not group:
                raise RuntimeError("QURL_OPT: gradients are sharded over different process groups")
            local = g.to_local()
        n = torch.linalg.vector_norm(local.float()).double() * f
        sq = n * n if sq is None else sq + n * n
    if sq is None:
        return None
    sq = sq.reshape(1)
    if group is not None and dist.get_world_size(group) > 1:
        parts = [torch.empty_like(sq) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, sq, group=group)
        sq = parts[0]
        for x in parts[1:]:
            sq = sq + x
    return torch.sqrt(sq[0])


def total_norm(clip, norm: str = "fp64"):
    """Global 2-norm of (f * g) over all (parameter, f) in clip, identical on every rank; None if no gradients."""
    if norm == "fp32":
        return _total_norm_fp32(clip)
    if norm == "fp64":
        return _total_norm_fp64(clip)
    raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")


def clip_and_step(optimizer, clip, max_norm: float, norm: str = "fp64") -> float:
    """Clip every gradient by min(1, max_norm / (total + 1e-6)), then step; skip the step if the norm is not finite.

    Returns the total norm before clipping (VeRL logs it as the actor's grad_norm).
    """
    total = total_norm(clip, norm)
    if total is None:
        optimizer.step()
        return 0.0
    if not torch.isfinite(total):
        print(f"WARN: grad_norm is not finite: {total}")
        optimizer.zero_grad()
        return float(total)
    coef = float(torch.clamp(max_norm / (total + 1e-6), max=1.0))
    for p, _ in clip:
        if p.grad is not None:
            p.grad.mul_(coef)   # the same coefficient on every rank and, at s = 2, in R4 and R5
    optimizer.step()
    return float(total)
