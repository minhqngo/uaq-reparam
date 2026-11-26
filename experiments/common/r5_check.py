"""Exactness check of R5 against R4 inside VeRL's own FSDP2 actor engine (Theorem 2(b)-(c), at s = 2).

No rollout is involved: every run takes K actor updates on a fixed batch through VeRL's FSDP2 engine (bf16 mixed
precision, FP32 master weights, the PPO loss with entropy bonus, and qurl.verl's optimizer patch). At s = 2 every
rescaling is exact, so
  R4: UAQ checkpoint (W_QKV/2, 2*gamma), QURL_OPT=plain (ordinary settings and clipping)
  R5: original checkpoint, QURL_OPT=r5 with QURL_S=2 (Theorem 2(b)-(c) settings, clip rule (c))
must give bit-identical weights after mapping R4's back (W = 2*W', gamma = gamma'/2), and identical gradient norms.
A repeat of R4 checks that the engine is deterministic; R5 with ordinary clipping (R5o) must differ (rule (c) matters).

Two batches, each as an experiment ran it (r5_check.sh runs all four arms and compares them):
  --batch gsm8k   S3, one GPU: the first n GSM8K training prompts with their reference solutions as responses and
                  seeded advantages; S3's clip norm (QURL_CLIP_NORM=fp32); saves every parameter (params.pt), and
                  compare reports the share of identical elements per group.
                    python r5_check.py run --batch gsm8k --arm R4 --model <0.5B UAQ s=2 checkpoint> --out <dir>
  --batch dapo    S4, all GPUs under torchrun: each GPU its own slice of DAPO prompts with seeded random responses;
                  S4's clip norm (fp64, reduced over the GPUs); each GPU hashes (SHA-256) its own shard of every
                  parameter, so a 7B check needs no full-model gathers, and compare reports identical shards.
                    torchrun --nproc_per_node 8 r5_check.py run --batch dapo --arm R5 --model <base> --out <dir>
  python r5_check.py compare <dir R4> <dir other>
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before CUDA initializes
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qurl" / "src"))   # the qurl package

GROUP_HELP = "W = q/k/v_proj.weight, gamma = input_layernorm.weight, rest = everything else"
# Per batch: the data, defaults and clip norm each experiment ran with.
BATCHES = {
    "gsm8k": dict(data="~/data/gsm8k/train.parquet", n=8, micro=2, wd=0.01, fsdp_size=1, norm="fp32"),
    "dapo": dict(data="~/data/s4/dapo17k.parquet", n=2, micro=1, wd=0.1, fsdp_size=-1, norm="fp64"),
}


def build_batch(tok, batch, data, rank, n, max_resp, seed):
    """Left-padded prompts + right-padded responses (VeRL's layout), as a no-padding TensorDict for the engine."""
    import pandas as pd
    import torch

    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    from verl.workers.utils.padding import left_right_2_no_padding

    df = pd.read_parquet(os.path.expanduser(data)).iloc[rank * n:(rank + 1) * n]
    p_ids = [tok(tok.apply_chat_template([dict(m) for m in p], add_generation_prompt=True, tokenize=False),
                 add_special_tokens=False).input_ids for p in df["prompt"]]
    if batch == "gsm8k":   # the reference solutions as responses
        r_ids = [tok(x["answer"], add_special_tokens=False).input_ids[:max_resp - 1] + [tok.eos_token_id]
                 for x in df["extra_info"]]
        g = torch.Generator().manual_seed(seed)
    else:                  # seeded random responses, one generator per rank
        g = torch.Generator().manual_seed(seed + rank)
        r_ids = [torch.randint(100, 5000, (int(torch.randint(max_resp // 2, max_resp, (1,), generator=g)),),
                               generator=g).tolist() + [tok.eos_token_id] for _ in range(n)]
    P, R, pad = max(map(len, p_ids)), max(map(len, r_ids)), tok.pad_token_id
    prompts = torch.tensor([[pad] * (P - len(x)) + x for x in p_ids])
    responses = torch.tensor([x + [pad] * (R - len(x)) for x in r_ids])
    p_mask = torch.tensor([[0] * (P - len(x)) + [1] * len(x) for x in p_ids])
    r_mask = torch.tensor([[1] * len(x) + [0] * (R - len(x)) for x in r_ids])
    attention_mask = torch.cat([p_mask, r_mask], dim=1)
    adv = torch.randn(n, 1, generator=g).expand(n, R).contiguous() * r_mask
    data = DataProto.from_single_dict(
        {"input_ids": torch.cat([prompts, responses], dim=1), "prompts": prompts, "attention_mask": attention_mask,
         "position_ids": compute_position_id_with_mask(attention_mask), "responses": responses,
         "response_mask": r_mask, "old_log_probs": torch.zeros(n, R), "advantages": adv},
        meta_info={"temperature": 1.0})
    return left_right_2_no_padding(data.to_tensordict())


def run(a):
    cfg = BATCHES[a.batch]
    os.environ["QURL_OPT"] = {"R4": "plain", "R5": "r5", "R5o": "r5"}[a.arm]
    os.environ["QURL_S"] = str(a.s)
    os.environ["QURL_CLIP_NORM"] = cfg["norm"]
    if a.arm == "R5o":   # R5's per-group settings, but the ordinary clip norm: drops rule (c)
        os.environ["QURL_CLIP"] = "ordinary"
    import torch
    import torch.distributed as dist
    from functools import partial
    from torch.distributed.tensor import DTensor
    from transformers import AutoTokenizer

    import qurl.verl  # noqa: F401  (optimizer patch, reads QURL_OPT / QURL_S / QURL_CLIP_NORM)
    from qurl.optim import group_of
    from verl.trainer.config import CheckpointConfig
    from verl.utils import tensordict_utils as tu
    from verl.workers.config import ActorConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
    from verl.workers.engine import EngineRegistry
    from verl.workers.utils.losses import ppo_loss

    if "RANK" in os.environ:   # torchrun
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group(backend="nccl")
    else:                      # a single process on GPU 0
        torch.cuda.set_device(0)
        dist.init_process_group(backend="nccl", init_method=f"file://{tempfile.mktemp()}", rank=0, world_size=1)
    rank, world = dist.get_rank(), dist.get_world_size()
    if a.batch == "gsm8k" and world != 1:
        raise SystemExit("--batch gsm8k is S3's single-GPU check; run it without torchrun")
    model_config = HFModelConfig(path=os.path.expanduser(a.model), load_tokenizer=False,
                                 override_config={"attn_implementation": "sdpa"}, use_remove_padding=False)
    engine_config = FSDPEngineConfig(forward_only=False, fsdp_size=cfg["fsdp_size"], strategy="fsdp2",
                                     ulysses_sequence_parallel_size=1, use_remove_padding=False, use_dynamic_bsz=False,
                                     micro_batch_size_per_gpu=a.micro, max_token_len_per_gpu=16384,
                                     full_determinism=True, seed=42)
    optimizer_config = FSDPOptimizerConfig(lr=a.lr, weight_decay=a.wd, clip_grad=a.clip, lr_scheduler_type="constant")
    engine = EngineRegistry.new(model_type="language_model", backend="fsdp2", model_config=model_config,
                                engine_config=engine_config, optimizer_config=optimizer_config,
                                checkpoint_config=CheckpointConfig())
    engine.initialize()
    # VeRL's full_determinism uses warn_only=True, which leaves SDPA's memory-efficient backward non-deterministic;
    # strict mode makes PyTorch pick deterministic kernels (or fail loudly on an op that has none).
    torch.use_deterministic_algorithms(True, warn_only=False)
    actor_config = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=-1, entropy_coeff=0.001)
    loss_fn = partial(ppo_loss, config=actor_config)
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(a.tokenizer or a.model))

    norms = []
    for _ in range(a.steps):
        batch = build_batch(tok, a.batch, a.data, rank, a.n, a.max_resp, seed=0)
        tu.assign_non_tensor(batch, global_batch_size=a.n * world, use_remove_padding=False, use_dynamic_bsz=False,
                             max_token_len_per_gpu=16384, micro_batch_size_per_gpu=a.micro, use_fused_kernels=False,
                             calculate_entropy=True)
        with engine.train_mode(zero_grad_on_exit=True):
            engine.optimizer_zero_grad()
            engine.forward_backward_batch(batch, loss_function=loss_fn, forward_only=False)
            norms.append(engine.optimizer_step())

    out = os.path.expanduser(a.out)
    params, hashes = {}, {}
    for n, p in engine.module.named_parameters():
        name = n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        t = (p.to_local() if isinstance(p, DTensor) else p).detach().float()   # one rank: the whole parameter
        if a.arm == "R4":   # map back to original coordinates; exact for s a power of two
            g = group_of(name)
            t = t * a.s if g == "W" else t / a.s if g == "gamma" else t
        if a.batch == "gsm8k":
            params[name] = t.cpu().clone()
        else:
            hashes[name] = hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
    rec = {"arm": a.arm, "s": a.s, "model": a.model, "grad_norms": norms, "steps": a.steps, "lr": a.lr,
           "wd": a.wd, "clip": a.clip}
    if a.batch == "gsm8k":
        os.makedirs(out, exist_ok=True)
        torch.save(params, os.path.join(out, "params.pt"))
        with open(os.path.join(out, "run.json"), "w") as f:
            json.dump({**rec, "n": a.n, "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}, f,
                      indent=1)
        print(f"{a.arm}: grad norms (before clipping) {norms}; saved {len(params)} tensors to {a.out}")
    else:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(hashes, gathered, dst=0)
        if rank == 0:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "run.json"), "w") as f:
                json.dump({**rec, "n_per_rank": a.n, "world": world, "torch": torch.__version__,
                           "device": torch.cuda.get_device_name(0), "hashes": gathered}, f)
            print(f"{a.arm}: grad norms (before clipping) {norms}; hashed {len(hashes)} tensors on {world} ranks "
                  f"-> {a.out}")
        dist.barrier()
    dist.destroy_process_group()


def compare(a):
    from qurl.optim import group_of

    ra, rb = (json.load(open(os.path.join(os.path.expanduser(d), "run.json"))) for d in (a.ref, a.other))
    if "hashes" not in ra:   # gsm8k: every parameter was saved
        import torch

        A, B = (torch.load(os.path.join(os.path.expanduser(d), "params.pt")) for d in (a.ref, a.other))
        assert A.keys() == B.keys(), "different parameter sets"
        print(f"{rb['arm']} vs {ra['arm']} after {ra['steps']} updates (s = {ra['s']}; {GROUP_HELP})")
        print(f"  grad norms {ra['arm']}: {ra['grad_norms']}\n  grad norms {rb['arm']}: {rb['grad_norms']}"
              f"\n  identical grad norms: {ra['grad_norms'] == rb['grad_norms']}")
        allsame = True
        for g in ("W", "gamma", "rest"):
            names = [n for n in A if group_of(n) == g]
            same = sum(int((A[n] == B[n]).sum()) for n in names)
            tot = sum(A[n].numel() for n in names)
            mx = max(float((A[n] - B[n]).abs().max()) for n in names)
            allsame &= same == tot
            print(f"  {g:<5}: {100 * same / tot:.4f}% of {tot} elements identical; max |difference| {mx:.3e}")
    else:                    # dapo: per-rank shard hashes
        assert ra["world"] == rb["world"], "different numbers of ranks"
        names = list(ra["hashes"][0])
        print(f"{rb['arm']} vs {ra['arm']} after {ra['steps']} updates on {ra['world']} GPUs (s = {ra['s']}; "
              f"{GROUP_HELP})")
        print(f"  grad norms {ra['arm']}: {ra['grad_norms']}\n  grad norms {rb['arm']}: {rb['grad_norms']}"
              f"\n  identical grad norms: {ra['grad_norms'] == rb['grad_norms']}")
        allsame = ra["grad_norms"] == rb["grad_norms"]
        for g in ("W", "gamma", "rest"):
            ns = [n for n in names if group_of(n) == g]
            same = sum(ha[n] == hb[n] for n in ns for ha, hb in zip(ra["hashes"], rb["hashes"]))
            tot = len(ns) * ra["world"]
            allsame &= same == tot
            print(f"  {g:<5}: {same} of {tot} parameter shards bit-identical")
    print("  BIT-IDENTICAL" if allsame else "  DIFFERENT")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, choices=["R4", "R5", "R5o"])
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--batch", choices=sorted(BATCHES), default="gsm8k")
    r.add_argument("--data", default=None, help="parquet file (default: the batch's)")
    r.add_argument("--tokenizer", default=None, help="tokenizer (default: the model's)")
    r.add_argument("--s", type=float, default=2.0)
    r.add_argument("--steps", type=int, default=3)
    r.add_argument("--n", type=int, default=None, help="sequences per GPU (default: the batch's)")
    r.add_argument("--max-resp", type=int, default=128)
    r.add_argument("--micro", type=int, default=None, help="micro-batch per GPU (default: the batch's)")
    r.add_argument("--lr", type=float, default=1e-5)
    r.add_argument("--wd", type=float, default=None, help="weight decay (default: the batch's)")
    r.add_argument("--clip", type=float, default=0.1)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("other")
    a = ap.parse_args()
    if a.cmd == "run":
        cfg = BATCHES[a.batch]
        a.data = a.data or cfg["data"]
        a.n = a.n if a.n is not None else cfg["n"]
        a.micro = a.micro if a.micro is not None else cfg["micro"]
        a.wd = a.wd if a.wd is not None else cfg["wd"]
        run(a)
    else:
        compare(a)


if __name__ == "__main__":
    main()
