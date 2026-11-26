# s2: UAQ against matched optimizer settings, bit for bit

Theorem 2 (Reparameterization) and Corollary 3 (Equivalence of the whole pipeline) say that QuRL with UAQ (Q/K/V weights ÷ s, input-norm gains × s) is QuRL without UAQ under per-group optimizer settings; at s = 2 every rescaling is exact in floating point, so the two runs should be bit-identical. A deterministic QuRL-style loop in plain PyTorch runs six arms for 20 rollout batches (80 AdamW updates) at η = 1e-6 and 1e-5 and fingerprints every step. The paper reports the outcome in Section 6.2 and Appendix C.3.

| | |
|---|---|
| **Paper** | Section 6.2, Matched optimizer settings reproduce UAQ exactly; Appendix C.3, Exact training loop (Table "Exact test of Corollary 3 at s = 2") |
| **Hardware** | One H100 NVL (94 GB), 7.7 min per arm (Appendix C.1, Table "Compute per experiment"); 12 arms for the two learning rates |
| **Software** | venv `qurl` (`setup.sh venvs`: Python 3.12, vLLM 0.33.0, whose dependencies bring torch and transformers); the paper's runs used torch 2.14.0+cu132. Each arm's `log.jsonl` records the torch version, not the transformers version |

## How it works

`s2_train.py` runs one arm of the loop. All arms share the data order, the sampling seeds and the initial model.

- **Data and model.** Qwen2.5-0.5B-Instruct (the model of the GSM8K PPO runs, [s3](../s3/README.md)) on GSM8K's training set: 20 rollout batches of 8 prompts × 4 samples, at most 256 new tokens, prompts in a seeded order (seed 0) with the chat template and a request for a `\boxed{}` answer; exact-match reward.
- **Rollout μ.** INT8 W8A8 fake quantization in FP32 for every decoder linear layer: per-output-channel absmax weight scales, dynamic per-token absmax activation scales, round to nearest, codes in [−127, 127]; `lm_head` unquantized. This is the quantizer class of Theorem 1. Tokens are sampled at temperature 1 by inverse CDF in float64 on the CPU, from per-step seeded uniforms.
- **Training π.** BF16 autocast with FP32 master weights; GRPO advantages (reward minus the group mean); decoupled PPO (clip 0.2) with TIS weight min(π<sub>old</sub>/μ, C = 2) and ACR's upper bound; 2 epochs × 2 minibatches, so 4 AdamW updates per batch; AdamW (β 0.9, 0.999; ε = 1e-8; weight decay λ = 0.01 on all parameters; single-tensor implementation); global-norm clipping at τ = 0.1.
- **Determinism.** `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, eager attention, TF32 and reduced-precision BF16 reductions off.
- **Fingerprints.** At every step, SHA-256 digests (16 hex digits) of the sampled tokens, μ, π<sub>old</sub>, and the parameters mapped to original coordinates (W = s·W′, γ = γ′/s) per group (W: q/k/v_proj weights; γ: input_layernorm weights; rest) and in all; plus the activity of clipping, TIS and ACR. The mapped parameters are saved after steps 1 and 20.
- **Two learning rates.** In FP32, 1 − ηλ rounds to exactly 1 when ηλ < 2<sup>−25</sup> ≈ 3·10<sup>−8</sup>, so at η = 1e-6 weight decay changes no weight. η = 1e-5 makes it active and lets PPO's clip and ACR bind. At 1e-5 the reward falls in every arm, so that configuration is a numerical stress test, not a training result.

| Arm | Setting | Prediction against R4 |
|---|---|---|
| R4 | UAQ (W<sub>QKV</sub>/2, γ·2); plain η, ε, λ; ordinary clipping | reference |
| R4_repeat | R4 again (`--arm R4`) | bit-identical: the pipeline is deterministic |
| R5 | no UAQ; Theorem 2(b)–(c): η·2 on W<sub>QKV</sub> and η/2 on γ, ε/2 and 2ε, λ/2 and 2λ; clipping norm on (2g<sub>W</sub>, g<sub>γ</sub>/2, g<sub>rest</sub>) | bit-identical at every step |
| R5o | R5 with ordinary clipping | differs once clipping binds (rule (c) matters) |
| R5x | no UAQ; learning rates matched only | differs |
| R3 | no UAQ; plain settings | differs |

## Run it

After the environment setup ([docs/environments.md](../../docs/environments.md): `setup.sh venvs`), on one GPU, from the repository root:

```bash
bash experiments/s2/s2_run.sh lr1e-6 --lr 1e-6
bash experiments/s2/s2_run.sh lr1e-5 --lr 1e-5
```

- `s2_run.sh <config_tag> [s2_train.py arguments]` runs R4, R4_repeat, R5, R5o, R5x and R3 in this order with `$PY_QURL` (default `~/venvs/qurl/bin/python`, from [common/env.sh](../common/env.sh)), passes the arguments to every arm, then writes `s2_compare.py`'s report to `compare.txt`.
- **Resuming.** An arm with a `done` file is skipped; an interrupted arm starts again at step 1. Running a finished tag again only rewrites `gpu.txt` and `compare.txt`; use a new tag for a new run.
- **Data and model.** Without `--data`, the first arm downloads GSM8K's official `train.jsonl` into `results/<config_tag>/gsm8k_train.jsonl` and the other arms read that file; `--data <file>` uses another copy. Qwen2.5-0.5B-Instruct comes from the Hugging Face Hub on first use ([docs/data.md](../../docs/data.md)).
- **Overrides.** Every other `s2_train.py` default is the paper's setting (`--s 2 --steps 20 --prompts 8 --group 4 --max-new 256 --epochs 2 --minibatches 2 --eps 1e-8 --wd 0.01 --tau 0.1 --tis-c 2 --clip-eps 0.2 --seed 0 --snap-steps 1,last`). A smoke test on a tiny random Qwen2 with a toy reward: `bash experiments/s2/s2_run.sh smoke --tiny --reward toy --steps 4 --max-new 24`.
- **Environment.** Only the paths of common/env.sh (`VENVS`, `PY_QURL`) and `HF_HOME`; `s2_train.py` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless it is set. No `DRY_RUN` or `FORCE`.

## Files

| File | What it does |
|---|---|
| `s2_run.sh` | Runs the six arms of one configuration in sequence, then `s2_compare.py` |
| `s2_train.py` | **frozen**. One arm of the loop; writes `log.jsonl` and the parameter snapshots. `experiments/rev/x4_train.py` imports it unchanged, and `experiments/rev/preflight.sh` checks its hash |
| `s2_compare.py` | Compares every arm with the reference (default R4): identical steps and the first divergent step per fingerprint, the reference's activity, and per-group snapshot differences |

`s2_train.py` is kept byte for byte, docstring included ([docs/frozen.md](../../docs/frozen.md)): its usage lines are relative to `experiments/s2/`, and it cites a document that is not part of this release.

## Outputs

Under `experiments/s2/results/<config_tag>/`:

| Path | Contents |
|---|---|
| `<arm>/log.jsonl` | step 0: arguments, initial fingerprints, torch version, GPU; steps 1-20: fingerprints, reward, response tokens, TIS truncation share, ACR count, clip share, gradient norms, seconds |
| `<arm>.log` | console output, one line per step |
| `<arm>/done` | marks a finished arm |
| `<arm>/params_step1.pt`, `params_step20.pt` | FP32 parameters in original coordinates after steps 1 and 20, about 2 GB each |
| `compare.txt` | `s2_compare.py`'s report |
| `gpu.txt` | GPU name, driver and memory in use at the start |
| `gsm8k_train.jsonl` | GSM8K's training set as downloaded |

## Analysis

`s2_run.sh` writes `compare.txt`. To compute it again from a configuration's outputs (any Python with numpy and torch; no GPU):

```bash
. experiments/common/env.sh
"$PY_QURL" experiments/s2/s2_compare.py experiments/s2/results/<config_tag> --ref R4
```

- **Table "Exact test of Corollary 3 at s = 2"** (Appendix C.3). In the block "steps identical to the reference", a step counts as identical when the `tok`, `mu`, `pi_old` and `params.all` columns all match; brackets give the first divergent step. Expected: 20/20 for R4_repeat and R5 under both learning rates; R5o, R5x and R3 differ from the first update on. "Max. weight diff. after step 20" is the largest of the three groups' differences at step 20 in the block "parameter snapshots vs. reference", which needs the `.pt` snapshots.
- **Appendix C.3, "Additional results" (activity of clipping, TIS and ACR).** From R4's `log.jsonl`: `grad_norms` lists each update's global gradient norm before clipping (four per step; updates with a nonzero gradient have a nonzero norm), `clip_frac` the share of a step's updates on which clipping bound (norm above τ), `tis_trunc_frac` the share of a batch's response tokens that TIS truncated, and `acr_kept` the token terms ACR kept. The "activity" line of `compare.txt` gives clipping's share of all 80 updates, the mean truncation share and the ACR terms summed over the 20 steps.
- **Section 6.2's other results come from other folders.** VeRL's FSDP2 actor at s = 2: `bash experiments/common/r5_check.sh gsm8k` (venv `verl` and the GSM8K data of `setup.sh gsm8k`; makes the s = 2 UAQ checkpoint with `python -m qurl.uaq` if it is missing) writes `experiments/s3/results/r5_check/compare.txt`. Expected: the R4 repeat and R5 bit-identical to R4 (two lines BIT-IDENTICAL) and R5o different (one line DIFFERENT). The rounding test at s = 1.5 is the revision job X4 (`experiments/rev/x4_run.sh`, on this loop; [rev](../rev/README.md)).
- **Tests.** `experiments/tests/test_frozen.py` checks `s2_train.py` against `experiments/frozen.sha256` and the `S2_SHA` pin in `rev/preflight.sh` (it has no self-test). `bash experiments/tests/shell/trace.sh s2_run` runs `s2_run.sh` and its as-run version in [`as_run/`](../../as_run/) with a stand-in Python; the two traces must be identical.
- The `qurl` package's loop (`python -m qurl.train`) builds on this loop but is new code; the paper's numbers for this experiment come from `s2_train.py`.
