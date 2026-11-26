# qurl: QuRL in PyTorch, and the experiments' shared code

This package implements the training algorithm of [QuRL: Efficient Reinforcement Learning with Quantized Rollout](https://arxiv.org/abs/2602.13953) (Li et al., ICLR 2026) in plain PyTorch, with a train + validation loop on GSM8K (`python -m qurl.train`). QuRL speeds up RL by generating rollouts with a quantized copy of the actor while the trainer keeps full-precision weights.

In the standalone loop the INT8 rollout is simulated (fake quantization): the loop is faithful to the algorithm but brings none of INT8's speedup, and it runs on one device.

The package is also the code the experiments in [`experiments/`](../experiments/README.md) share: the INT8 quantizer, UAQ checkpoints, the optimizer settings of arm R5, and `qurl.verl`, which runs QuRL inside VeRL v0.9.1 with vLLM's real INT8 kernels on one or several GPUs. These pieces were consolidated from the experiments' own copies after the runs, and the tests show them bit for bit equal to the code as it ran ([`as_run/`](../as_run/README.md); [docs/frozen.md](../docs/frozen.md)). The loop builds on the experiments' standalone loop (`experiments/s2/s2_train.py`).

## Modules

| Module | Contents |
|---|---|
| `qurl.quant` | the per-row absmax INT8 quantizer: scale = row absmax × fl32(1/127), codes = round(w / scale) clamped to ±127 |
| `qurl.int8_w8a8` | the INT8 W8A8 rollout format: vLLM's compressed-tensors configuration (`int8_w8a8_config.json`), the names of the quantized linear weights, and vLLM's `hf_overrides` (`python -m qurl.int8_w8a8 hf-overrides [--max-pos N] [--bf16]`) |
| `qurl.fakequant` | INT8 W8A8 fake quantization of a model's linear layers: the standalone loop's quantized rollout |
| `qurl.sampling` | batched sampling that records the behavior policy's log-probabilities, and the training forward |
| `qurl.loss` | the TIS weight and ACR's clip bound, as per-token PPO losses |
| `qurl.optim` | Theorem 2(b)-(c): per-group learning rate, Adam ε and weight decay, and clipping rule (c), with the two clip-norm computations the experiments ran (`norm="fp32"` and `"fp64"`) |
| `qurl.uaq` | UAQ with an exact s = 2 probe; `python -m qurl.uaq` writes UAQ checkpoints |
| `qurl.gsm8k` | GSM8K problems, prompt and exact-match reward |
| `qurl.train` | the standalone train + validation loop (GRPO, decoupled PPO with TIS + ACR, optional UAQ) |
| `qurl.verl` | the same components inside VeRL v0.9.1: the loss (`acr`), the optimizer patch (`r5_optim`) and the vLLM worker extension that re-quantizes the INT8 rollout at every weight sync (`int8_rollout`); needs VeRL and vLLM |

## The algorithm and where it lives

| QuRL (paper) | Here |
|---|---|
| **Quantized rollout** (Sec. 4, 5): the old actor is quantized for rollout, θ̂_old = Q(θ_old), at every RL step. Weights have channel-wise scales and activations token-wise scales; the KV cache is not quantized. | `qurl.fakequant`: INT8 W8A8 fake quantization of every linear layer but `lm_head`, re-quantized at every rollout, with `qurl.quant`'s per-row absmax quantizer. |
| **Decoupled PPO** (Eq. 4): the behavior policy μ, which sampled the tokens, is the quantized old actor; the proximal policy π_old, which clips the ratio, is the full-precision old actor. | `qurl.sampling.generate` records μ while sampling.<br>`qurl.train.ppo_update` computes π_old and ρ = π_old / μ. |
| **TIS** (Eq. 5): weight each token by min(ρ, C). | `qurl.loss.tis_acr_terms`, as a token-mean over each minibatch. |
| **ACR** (Eq. 9): the upper clip bound becomes (1 + ε_high) / r, with r = min(1, C / ρ). This only raises it for tokens whose TIS weight was truncated. | The same loss, on PPO's dual-clipped objective. |
| **UAQ** (Sec. 4.3): a one-time invariant scaling before training. W_{Q,K,V} are divided by s, and the input-layernorm gain, which absorbs the activation scale, is multiplied by s; s = 1.5. | `--uaq-s 1.5`: `qurl.uaq.check` rescales the loaded model and checks it exactly.<br>`python -m qurl.uaq` writes a UAQ checkpoint. |

**Not implemented:**

- the paper's FP8 rollout (it evaluates both INT8 and FP8);
- in the standalone loop, real INT8 kernels (hence no speedup) and training on several GPUs. `qurl.verl` has both, inside VeRL.

The paper analyses what the quantized rollout and UAQ do to training.

## Installation

```bash
pip install -e ./qurl            # torch only: the quantizer and the loss
pip install -e "./qurl[train]"   # + transformers: the training loop and UAQ
pip install -e "./qurl[test]"    # + pytest and what the tests use
```

The package was tested with Python 3.12, torch 2.11 and transformers 5.9. Setting `PYTHONPATH=<repo>/qurl/src` instead of installing also works.

## Training: `python -m qurl.train`

`qurl.train` runs QuRL on GSM8K on one device, with Hugging Face transformers. Each RL step:

1. **Rollout:** the actor, fake-quantized to INT8 W8A8 by `qurl.fakequant` (re-quantized from the current weights), samples `--group` responses to each of `--prompts` training problems at temperature 1, recording each token's log-probability μ.
2. **Advantages:** the reward is 1 when the final answer (the last `\boxed{}`, else the last number) is right, else 0. The GRPO advantage is the reward minus its group's mean, divided by the group's standard deviation.
3. **Proximal policy:** the full-precision actor's log-probabilities π_old of the same tokens, computed on the update's micro-batches, give ρ = π_old / μ.
4. **Update:** `--ppo-epochs` passes of `--minibatches` AdamW steps, each on the token-mean of the TIS + ACR loss, with global-norm gradient clipping.

The training forward runs in BF16 autocast over FP32 master weights. Validation runs before training, every `--val-every` steps and at the end: greedy decoding of `--val-size` GSM8K test problems by the full-precision actor (`--val-policy fp`, the default), its INT8 copy (`int8`), or both.

```bash
python -m qurl.train --out runs/qurl --steps 100                         # QuRL without UAQ
python -m qurl.train --out runs/qurl_uaq --steps 100 --uaq-s 1.5         # QuRL with UAQ
python -m qurl.train --out runs/rl --steps 100 --no-quantize-rollout     # full-precision rollout (baseline)
```

The defaults:

- **Model:** Qwen2.5-0.5B-Instruct. The paper trains this model on GSM8K, but with PPO and a critic; this loop uses GRPO, which needs no critic.
- **Batch:** 16 problems × 8 responses per step, responses up to 512 tokens.
- **Optimizer:** lr 1e-6, ε 0.2, C = 2, two AdamW steps per RL step. The paper does not state its C; 2 is the value this project's experiments used.

`python -m qurl.train --help` lists every option. GSM8K is downloaded on first use from [the official repository](https://github.com/openai/grade-school-math) to `~/.cache/qurl/gsm8k` (`--data-dir` to change).

The outputs, in `--out`:

- `config.json`;
- `metrics.jsonl`, with one record per step and one per validation:
  - per step: reward, response length, loss, gradient norm, clip fractions, TIS truncation and ACR shares, the largest ρ, and the paper's behaviour-to-proximal KL, E_μ[log μ − log π_old];
  - per validation: accuracy and mean response length for each policy;
- `final/`: the trained model in Hugging Face format, in UAQ coordinates if UAQ was applied (the same function).

**Cost.** On a GPU with 12 GB, a 3-step smoke run took 347 s. Its settings: `--prompts 8 --group 4 --max-new 256 --micro-batch 4`, UAQ at 1.5, and validation on 32 problems with both policies.

- **Time:** about 29 s per rollout, 18–30 s per update, and 50 s per validation.
- **Memory:** the peak, 12.7 GiB, exceeded the card, so the driver spilled into system memory. The 0.5B model's FP32 weights, gradients and AdamW states alone take about 8 GB. `--grad-ckpt` and a smaller `--micro-batch` reduce the activation memory on top of that.

The default settings (16 × 8 responses of up to 512 tokens) are sized for a larger GPU.

## UAQ checkpoints

`python -m qurl.uaq --model <hub id or directory> --s 1.5 --out <dir>` writes, for training with another framework:

- the rescaled model, in FP32, so that W / s is rounded once (BF16 storage would round it again);
- its tokenizer;
- `uaq.json`, recording s, the source model, the number of rescaled tensors and the checks.

The q/k/v biases stay as they are, which keeps the model's function unchanged. The rescaling is checked in FP32 on a fixed prompt; `--uaq-s` in `qurl.train` runs the same checks:

- **Exact probe:** rescaled by 2, where every product and quotient is exact, the logits must be bit-identical, and undoing the probe must restore every weight. This catches a rescaling of the wrong tensors.
- **Comparison at s:** at a power of two the logits must be bit-identical; otherwise they may differ only by FP32 rounding.

The RL experiments train from these FP32 checkpoints. The rollout tests need checkpoints stored like the original instead, in BF16:

```bash
python -m qurl.uaq --model Qwen/Qwen2.5-0.5B-Instruct --storage source --s 1.5 2 --out <root>
```

writes `<root>/uaq_s1.5` and `<root>/uaq_s2`, copies of the downloaded checkpoint in which only W_{Q,K,V} and the input-layernorm gains change (computed in FP32, stored in the source dtype), and prints one JSON line per s with the share of INT8 and FP8 Q/K/V codes that BF16 storage of W / s re-rounds. It runs no logit check: the rollout tests compare the models through the quantizer itself. `experiments/e0/make_uaq_checkpoints.py` calls it with the rollout tests' command line.

## QuRL in VeRL: `qurl.verl`

The experiments' RL runs use VeRL v0.9.1 with vLLM 0.24 ([docs/environments.md](../docs/environments.md)). VeRL's processes import `qurl.verl` by name, from `qurl/src` on `PYTHONPATH`; the package is not installed into VeRL's environment, whose `uv sync --frozen` would remove it. [`experiments/common/verl.sh`](../experiments/common/verl.sh) adds the overrides:

```
actor_rollout_ref.model.external_lib=qurl.verl
actor_rollout_ref.actor.policy_loss.loss_mode=qurl_acr
algorithm.rollout_correction.rollout_is=token algorithm.rollout_correction.rollout_is_threshold=1e30
+actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=compressed-tensors
+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides=<python -m qurl.int8_w8a8 hf-overrides>
+actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=qurl.verl.int8_rollout.QuRLWorkerExtension
```

| Piece | What it does | Environment variables |
|---|---|---|
| `qurl.verl.acr` | registers the policy loss `qurl_acr`: TIS weight min(ρ, C) and ACR's upper clip bound, on `qurl.loss` | `QURL_TIS_C` (C, default 2.0) |
| `qurl.verl.r5_optim` | patches VeRL's FSDP2 actor: three parameter groups (Q/K/V weights, input-layernorm gains, the rest) with Theorem 2(b)'s settings, and the clip norm by rule (c); with plain settings, the same code path with s = 1 | `QURL_OPT` (`r5` or `plain`; unset leaves VeRL's optimizer), `QURL_S`, `QURL_CLIP=ordinary` (R5's groups with the ordinary norm), `QURL_CLIP_NORM` (`fp64`, the default: float64 sums of squares, summed over the FSDP shard group; `fp32`: the single-GPU arithmetic of the GSM8K runs) |
| `qurl.verl.int8_rollout` | `QuRLWorkerExtension`, loaded by vLLM in its worker processes: at every weight sync it quantizes each incoming FP32 linear weight row by row with `qurl.quant` and writes the codes and scales into vLLM's live INT8 layers; everything else takes VeRL's load path. One replica per GPU; tensor parallelism is refused | `QURL_E3_PATH` (per-sync log of code flips, scale changes, quantization error and ties), `QURL_INT8_DUMP_DIR` (test dump of layer 0's codes, for `experiments/common/check_int8_dump.py`), `QURL_REFIT_S3_COMPAT=1` (the GSM8K runs' log format and dump schedule) |

The module docstrings give the details; [docs/frozen.md](../docs/frozen.md) explains the two flags that keep each experiment on the code path it ran.

## Tests

Run the tests from `qurl/`:

```bash
python -m pytest
```

Everything runs on the CPU, except two tests that need CUDA (marker `gpu`). Tests marked `as_run` compare with the experiment code as it ran, which they read from [`as_run/`](../as_run/README.md) (or from `QURL_AS_RUN_DIR`, a folder with the same layout). The few VeRL and vLLM names that code imports are replaced by stand-ins, so neither VeRL nor vLLM is needed. A missing as-run file fails its test instead of skipping it (`-m "not as_run"` deselects them); other tests whose requirements are missing are skipped.

| File | What it shows |
|---|---|
| `test_quant.py` | The quantizer equals the original and an independent numpy quantizer, including on BF16 weights with exact rounding ties.<br>It rounds half to even, and a power-of-two absmax gives an exact power-of-two scale.<br>It is exactly homogeneous under powers of two, and at s = 1.5 only near-ties move.<br>CPU and CUDA give identical codes and scales (GPU). |
| `test_loss.py` | `tis_acr_terms` matches an independent float64 implementation of Eq. 9.<br>Without truncation, it is PPO's dual-clipped loss times ρ, bit for bit.<br>Its token-mean equals the original loss, and so do the gradients, bit for bit. |
| `test_uaq.py` | On a tiny random Qwen2, rescaling by 2 preserves the logits bit for bit.<br>`check` equals the original's record.<br>Four wrong rescalings fail the probe and leave the weights untouched.<br>The command line writes an FP32 checkpoint rescaled once, byte-identical to the original script's. |
| `test_fakequant.py` | A fake-quantized linear layer equals an independent float64 INT8 W8A8 computation.<br>Every linear layer but `lm_head` is patched, and restored afterwards; re-entering re-quantizes the current weights.<br>UAQ at s = 2 leaves the INT8 rollout's logits bit-identical. |
| `test_sampling.py` | The μ recorded while sampling with the KV cache equals a full forward pass, with and without INT8 and at another temperature.<br>Seeded sampling is reproducible; greedy decoding takes the argmax.<br>Stop tokens end responses; left padding does not change a greedy response. |
| `test_gsm8k.py` | Answer extraction (boxed, last number, commas, dollar signs), the reward, and parsing the official files (offline). |
| `test_as_run_verl.py` | The INT8 W8A8 configuration and `hf_overrides` are the bytes the as-run launchers built.<br>The ACR loss, its gradients and metrics equal S3's and S4's.<br>The worker extension, on a fake vLLM model over three syncs streamed in buckets, writes the same codes, scales, forwarded tensors, log lines and dumps as S3's extension (with `QURL_REFIT_S3_COMPAT=1`) and S4's (default), and its codes equal an independent quantization.<br>The per-sync log (`QURL_E3_PATH`) runs on the CPU and its flip shares are the codes' actual changes; S4's as-run log needs CUDA, so these CPU tests do not compare with it. |
| `test_as_run_optim.py` | The optimizer plug-in, driven through stand-ins for VeRL's FSDP engine for several AdamW steps, leaves the weights bit-identical to S3's plug-in (`QURL_CLIP_NORM=fp32`) and S4's (`fp64`): plain settings, R5 at s = 1.5 and 2, R5 with the ordinary norm, binding and non-binding clips. |
| `test_optim_mp.py` | The `fp64` clip norm under FSDP2 on 1, 2 and 3 CPU processes (gloo; 3 gives uneven shards): identical on every rank and equal to a float64 reference.<br>R5 is bit-identical to R4 across ranks; an R4 repeat equals R4; R5 with the ordinary clip differs.<br>The 3-process output equals that of S4's test as it ran. Also a script: `python tests/test_optim_mp.py --nproc 2`. |
| `test_as_run_uaq.py` | `python -m qurl.uaq` writes S3's FP32 checkpoint byte for byte (`uaq.json` aside).<br>`--storage source` writes the rollout tests' BF16 checkpoints and JSON lines byte for byte, through the library and through `experiments/e0/make_uaq_checkpoints.py`. |
| `test_train.py` | On a tiny random Qwen2 with a toy task (CPU, offline):<br>- the loop trains, validates at the configured steps with both policies, logs every metric and saves the model;<br>- with a zero learning rate every ratio π / π_old is exactly 1, because π_old is computed on the update's own micro-batches;<br>- runs are reproducible, and gradient checkpointing does not change them;<br>- UAQ at s = 2 leaves the first INT8 rollout and π_old unchanged;<br>- the full-precision rollout has no behaviour-proximal mismatch.<br>Also: GRPO advantages, configuration checks and the command line. |

## Relation to the experiment code

- **The experiments run this package.** Version 0.4.0 replaced the experiments' own copies (`experiments/s3/qurl_verl/`, `experiments/s4/qurl_verl/`, the UAQ checkpoint scripts and the R5 checks) with `qurl.verl`, `qurl.optim`, `qurl.int8_w8a8` and `qurl.uaq`. [`as_run/`](../as_run/README.md) keeps the copies as they ran, and the `as_run` tests compare with them. Where the copies of different experiments had diverged, two environment variables select each experiment's behaviour ([docs/frozen.md](../docs/frozen.md)).
- **UAQ checkpoints:** `uaq.json` records the exact s = 2 probe where S3's script recorded a fixed tolerance; the weights are byte-identical.
- **The loss** keeps the experiments' per-token arithmetic; the loop aggregates it as a token-mean, which is what the experiments ran.
- **Errors:** `qurl.uaq.check` raises `UAQCheckError` instead of `SystemExit`; the command line exits with the same message.
- **The loop is new.** It follows the experiments' standalone loop (`experiments/s2/s2_train.py`): fake-quantized INT8 rollout, float64 inverse-CDF sampling, GRPO, and decoupled PPO with TIS and ACR. It is built from the package's own pieces, and differs from that loop in four ways:
  - **Quantizer:** `qurl.quant`'s (scale = absmax · fl32(1/127)), for weights and activations alike.
  - **Loss:** `qurl.loss.tis_acr_terms`, PPO's loss with the dual clip, as the experiments ran it.
  - **Advantages:** GRPO divides by the group's standard deviation.
  - **Validation:** added.

  The experiment's arms and fingerprints are not part of it.
