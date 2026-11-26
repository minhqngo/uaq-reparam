# Environments

The experiments use three Python environments and one source checkout of VeRL. [`experiments/common/setup.sh`](../experiments/common/setup.sh) builds all of them in user space, without root or Docker (the 8-GPU node's driver setup is the exception; see below). Every step can be re-run safely: it skips what is already done.

| Environment | Built by | Software (as the experiments ran) | Used by |
|---|---|---|---|
| `$VENVS/qurl` | `setup.sh venvs` | Python 3.12, vLLM 0.33.0, torch 2.14.0+cu132 (CUDA 13.2) | rollout invariance (`h100`, `e0`'s scripts), the exact loop (`s2`), the rounding test and re-rounding draws (`rev` X4, X6), the Q/K/V-only test (`qkv`) |
| `$VENVS/llmc` | `setup.sh venvs` | Python 3.12, llm-compressor 0.15.0, compressed-tensors 0.20.1 | writing the INT8 W8A8 checkpoints of the rollout tests (CPU only) |
| `$VENVS/verl` | `setup.sh verl` | VeRL v0.9.1 with its `uv.lock` ("vllm + fsdp"): vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.9.0, compressed-tensors 0.17.0; flash-attention 2.8.3 only for the DAPO runs | every RL run (`s3`, `e2`, `s4`, `rev` X3 and X5) and the scoring on vLLM 0.24 (`rev` X1-X3 and X7) |

`setup.sh venvs` pins vLLM and llm-compressor to the versions above (`VLLM_VERSION` and `LLMC_VERSION` override the pins). `setup.sh verl` installs VeRL's own lock file, so its versions are fixed by VeRL v0.9.1.

## Paths

Every script reads its paths from [`experiments/common/env.sh`](../experiments/common/env.sh). Set any of these variables before running a script to change them.

| Variable | Default | What it is |
|---|---|---|
| `QURL_EXP` | this checkout's `experiments/` | experiment code; results go to `$QURL_EXP/<experiment>/results/` |
| `QURL_SRC` | this checkout's `qurl/src` | the `qurl` package, put on `PYTHONPATH` |
| `VENVS` | `~/venvs` | the three environments above (`PY_QURL`, `PY_LLMC`, `PY_VERL` are their interpreters) |
| `DATA_ROOT` | `~/data` | datasets: `gsm8k/` (VeRL's GSM8K parquet files), `s4/` (DAPO-Math-17k, AIME 2024, MATH-500) |
| `MODELS` | `~/qurl/models` | the FP32 UAQ checkpoints of the RL runs (`python -m qurl.uaq`) |
| `S1_WORK` | `~/e0_work` | the rollout tests' BF16 UAQ and INT8 W8A8 checkpoints |
| `HF_HOME` | Hugging Face's default | model cache; models download on first use |

**How the `qurl` package reaches VeRL.** `env.sh` puts `qurl/src` on `PYTHONPATH`, so VeRL's Ray workers and vLLM's worker processes import `qurl.verl` from this checkout. The package is never installed into `$VENVS/verl`: VeRL's `uv sync --frozen` would remove it. The launchers pass `actor_rollout_ref.model.external_lib=qurl.verl` and `worker_extension_cls=qurl.verl.int8_rollout.QuRLWorkerExtension` to VeRL.

## Setup, by experiment

Run from the repository root.

```bash
# Rollout invariance, exact loop, rounding test, re-rounding draws (one GPU)
bash experiments/common/setup.sh venvs

# GSM8K PPO, the recorded run, the revision jobs (one GPU)
bash experiments/common/setup.sh verl --critic-patch
bash experiments/common/setup.sh gsm8k

# DAPO at 1.5B and 7B (eight GPUs; the node needs a driver first, see below)
bash experiments/common/setup.sh verl --nccl-no-ib --flash-attn build
bash experiments/common/setup.sh s4
```

- **`--critic-patch`** (GSM8K PPO): VeRL v0.9.1's critic loader hard-codes flash-attention. The patch, two lines in `verl/utils/model.py`, makes it use the configured attention, since these runs train with SDPA. It is the only change to VeRL. GRPO (DAPO) has no critic and does not need it.
- **`--nccl-no-ib`** (DAPO): turns NCCL's InfiniBand transport off for the user (`~/.nccl.conf`). The runs use a single node, whose GPUs talk over NVLink.
- **`--flash-attn build`** (DAPO): builds flash-attention 2.8.3 for SM90 from source (30-60 minutes; needs `nvcc` 13.x). Without it, the trainer uses SDPA.
- **`setup.sh gsm8k`** runs VeRL's GSM8K preprocessing into `$DATA_ROOT/gsm8k` and downloads Qwen2.5-0.5B-Instruct.
- **`setup.sh s4`** checks the node under load (`experiments/s4/check_node.py`), downloads Qwen2.5-Math-1.5B and -7B, writes their FP32 UAQ checkpoints at s = 1.5 and 2 on the CPU (about 30 GB each at 7B), and prepares the data (`experiments/s4/prepare_data.py`). `SIZES=1.5b` limits it to one size.
- **The 8-GPU node.** [`experiments/s4/bootstrap_node.sh`](../experiments/s4/bootstrap_node.sh) installs the NVIDIA driver (branch 580), Fabric Manager and the CUDA 13.0 toolkit on a fresh Ubuntu 24.04 node, and checks the GPUs, NVLink and disks. It needs root.
- Each RL run records its stack in its results folder (`env.txt`), and every setup records it in `experiments/s3/env.txt` or `experiments/s4/env.txt`.

## Hardware

The single-GPU experiments ran on one H100 NVL (94 GB), the DAPO runs on eight H100 SXM (80 GB) in one node, and the analyses and simulations on a CPU. The paper's compute table (Appendix C.1) gives run times. The INT8 rollouts and scores used vLLM's CUTLASS INT8 kernel on the H100 (the runs log the kernel vLLM selected). On a GPU where vLLM selects another INT8 kernel, the rounding, and so the numbers, can differ.

## Tests

The tests need no GPU and none of the three environments. Run them from the repository root:

```bash
# the qurl package, including the equivalence tests with the as-run code in as_run/
cd qurl && uv run --no-project --with torch --with numpy --with pytest --with "transformers==5.9.0" \
  --with tokenizers --with safetensors --with huggingface_hub python -m pytest && cd ..

# the frozen analyses: hashes, pins and self-tests
cd experiments/tests && uv run --no-project --with torch --with numpy --with pytest --with safetensors \
  --with "transformers==5.9.0" python -m pytest && cd ../..

# the launch traces against the as-run launchers (bash and Python only)
bash experiments/tests/shell/trace.sh
```

[`docs/frozen.md`](frozen.md) explains what each suite proves. Tests whose requirements are missing are skipped and say why. Five pin checks are always skipped: the hashes of the H1-H3 and tracking analyses are pinned only in their registration records, which this release does not include.
