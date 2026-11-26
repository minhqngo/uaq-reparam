# s3: GSM8K PPO in VeRL: a reproduction attempt and the UAQ experiment

This experiment runs QuRL's GSM8K PPO setting (VeRL's PPO quickstart with Qwen2.5-0.5B-Instruct: a critic, batch 256, 435 steps) with BF16 or QuRL's INT8 W8A8 rollouts. Two runs test whether QuRL's reported accuracies reproduce at its stated learning rate of 1e-5. Six pre-registered arms (R1-R6) at 1e-6 and s = 1.5 test whether UAQ and Theorem 2's matched optimizer settings without UAQ reach the same late accuracy (H1), whether UAQ's effect is specific to quantization (H2) and whether QuRL's control, a global learning-rate increase, matches UAQ (H3). The paper reports the experiment in Section 6.4, "GSM8K PPO: a reproduction attempt and the UAQ experiment", with details in Appendix C.6 and the registration in Appendix F.

| | |
|---|---|
| **Paper** | Section 6.4, Table "Registered tests and main contrasts"; Appendix C.6, "GSM8K PPO" (settings table, Table "The UAQ experiment by arm", Figure "The 22 runs of the UAQ experiment"); Appendix F, "Pre-registrations" (paragraph "H1-H3", Table "Every registered endpoint of H1-H3"); R5's gate in VeRL: Appendix C.3, "Exact training loop"; the INT8 refit: Appendix C.4, "Implementation in VeRL" |
| **Hardware** | One H100 NVL (94 GB): 4.2-5.5 h per 435-step run, 104 h for the 22 runs of the UAQ experiment, 2.9 h and 4.9 h for the two runs at 1e-5 (Appendix C.1, Table "Compute per experiment"). On another GPU, vLLM may select another INT8 kernel ([docs/environments.md](../../docs/environments.md#hardware)) |
| **Software** | `$VENVS/verl` from `experiments/common/setup.sh verl --critic-patch`: VeRL v0.9.1 with its lock file (vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.9.0, Python 3.12), SDPA attention (no flash-attn), a two-line patch to VeRL's critic loader; the `qurl` package from `qurl/src` on `PYTHONPATH`. The analyses need only Python's standard library |

## How it works

- **`pilot.sh`** runs one VeRL PPO job (`python -m verl.trainer.main_ppo` with Hydra overrides) in QuRL's GSM8K setting:
  - Qwen/Qwen2.5-0.5B-Instruct for actor, reference and critic; VeRL's GSM8K parquet files (7,473 training and 1,319 test problems);
  - batch 256, PPO mini-batch 64, prompts up to 320 tokens (every prompt fits in 256), responses up to 512, 15 epochs = 435 steps;
  - actor AdamW at 1e-6 with VeRL's defaults (weight decay 0.01, gradient clip 1.0, constant rate), critic at 1e-5; KL penalty 0.001 in the reward and entropy bonus 0.001, as in VeRL's documented PPO baseline (v0.9.1 turns both off unless set);
  - vLLM rollouts at temperature 1; greedy validation on the test set with the rollout engine, so INT8 runs are scored with the INT8 policy; validation at the last step only, unless `trainer.test_freq` is given (the 435-step runs validate every 29 steps); SDPA attention without sequence packing; one GPU; no checkpoints.
  - `ARM=R1` (default) samples in BF16. `ARM=R3` is QuRL: `qurl.verl` re-quantizes every synced attention and MLP weight into vLLM's INT8 W8A8 layers at every weight sync (per-row absmax weights, dynamic per-token activations, `lm_head` in BF16), with token-level TIS (cap C = `QURL_TIS_C`, default 2) and ACR as the policy loss (`loss_mode=qurl_acr`).
  - Run directly, it trains with VeRL's default optimizer and FSDP1: the pilots and the reproduction at 1e-5.
- **`arm.sh`** runs the arms through `pilot.sh`, all on an FSDP2 actor with `qurl.verl`'s optimizer path, so every arm runs the same optimizer and clipping code (`qurl_arm` in [`common/verl.sh`](../common/verl.sh)). With s = `QURL_S` = 1.5 and η = `BASE_LR` = 1e-6:

  | Arm | Rollout | Change | `QURL_OPT` |
  |---|---|---|---|
  | R1 | BF16 | none | `plain` |
  | R2 | BF16 | UAQ checkpoint (W_QKV/s, input-norm gain × s) for actor and reference | `plain` |
  | R3 | QuRL INT8 | none | `plain` |
  | R4 | QuRL INT8 | UAQ checkpoint | `plain` |
  | R5 | QuRL INT8 | Theorem 2(b)-(c): Q/K/V weights at lr sη, Adam ε/s, decay λ/s; norm gains at η/s, sε, sλ; clip norm on (s·g_W, g_γ/s, g_rest) | `r5` |
  | R6 | QuRL INT8 | actor learning rate sη | `plain` |

  The critic starts from the original model in every arm.
- **`uaq_queue.sh`** runs the registered plans, 435 steps each with validation every 29 steps: `--plan main` (R3, R4, R5 for seeds 1-3, then R1, R2, R6 for seeds 1-3) and `--plan seeds45` (R4 and R5 for seeds 4-5, for H1). Seed k sets `data.seed=k` (prompt order) and `actor_rollout_ref.rollout.seed=42+k`; the arms of a seed share both. Before the runs it writes the s = 1.5 UAQ checkpoint if missing (`python -m qurl.uaq`, FP32, on the CPU) and runs R5's gate if `experiments/s3/results/r5_check/compare.txt` is missing (`experiments/common/r5_check.sh gsm8k`: three actor updates on a fixed batch at s = 2, where R5 and an R4 repeat must be bit-identical to R4, and R5 with ordinary clipping must differ). It stops unless R5 and the R4 repeat are bit-identical to R4.
- **`h1_analysis.py`, `h23_analysis.py`** apply the registered rules:
  - The primary endpoint is late accuracy, the mean of the validations at steps 319, 348, 377, 406 and 435.
  - Contrasts are paired by seed, with t-intervals on n - 1 degrees of freedom: H1 is R4 - R5 (seeds 1-5), H2 the interaction (R4 - R3) - (R2 - R1) (seeds 1-3), H3 R6 - R4 (seeds 1-3).
  - H1 and H2 are supported if the 90% CI lies within ±2 points and contradicted if the 95% CI excludes 0; H3 the other way round (supported if the 95% CI excludes 0, contradicted if the 90% CI lies within ±2 points); otherwise inconclusive.
  - Secondary endpoints are supportive only and use the same rule: final accuracy (step 435), reward AUC (mean training score over all steps) and, for H2 and H3, early reward (steps 1-58), with the ±2-point margin; the mismatch, mean k3 over all steps, as a ratio with bounds 0.80-1.25 (for H2 the ratio of ratios (R4/R3)/(R2/R1)).
  - Also reported: the sensitivity contrast R4 - R3 (`h1_analysis.py`, seeds 1-3); the simple effects R4 - R3, R2 - R1 and R6 - R3 (descriptive); and, exploratory, H1-H3 repeated without the seeds where a run collapsed (late accuracy below 10%).
  - Verdicts print only when every registered run of a contrast is complete; completed runs are never excluded for their outcome.

## Run it

After the GSM8K PPO setup in [docs/environments.md](../../docs/environments.md) (`setup.sh verl --critic-patch`, then `setup.sh gsm8k`), from the repository root:

```bash
# Reproduction at QuRL's stated learning rate, one run per rollout format
bash experiments/s3/pilot.sh repro_R1_lr1e-5 435 actor_rollout_ref.actor.optim.lr=1e-5 trainer.test_freq=29
ARM=R3 bash experiments/s3/pilot.sh repro_R3_lr1e-5 435 actor_rollout_ref.actor.optim.lr=1e-5 trainer.test_freq=29

# 10-step pilots at 1e-6, validated at step 10
bash experiments/s3/pilot.sh pilot_R1 10
ARM=R3 bash experiments/s3/pilot.sh pilot_R3 10

# UAQ experiment: the prerequisites (the queue makes them if missing), then 18 + 4 runs
. experiments/common/env.sh                       # paths; puts qurl/src on PYTHONPATH
CUDA_VISIBLE_DEVICES= "$PY_VERL" -m qurl.uaq --model Qwen/Qwen2.5-0.5B-Instruct --s 1.5 \
  --out "$MODELS/qwen0.5b-instruct-uaq1.5"
bash experiments/common/r5_check.sh gsm8k         # R5's gate on this GPU; writes the s = 2 checkpoint if missing
bash experiments/s3/uaq_queue.sh                  # --plan main
bash experiments/s3/uaq_queue.sh --plan seeds45
# One run by hand, as the queue calls it (R4, seed 1)
bash experiments/s3/arm.sh R4 uaq_R4_s1 435 trainer.test_freq=29 data.seed=1 actor_rollout_ref.rollout.seed=43
```

- **Tags.** `pilot.sh` refuses a tag whose `metrics.jsonl` exists, so give every run its own tag. The queue's tags are fixed (`uaq_<arm>_s<seed>`, such as `uaq_R4_s1`), and the analyses read them; the queue skips a tag whose `summary.txt` exists.
- **Resuming.** Start the queue again. Finished runs are skipped; an unfinished run's folder is moved to `<tag>.incomplete.<unix time>` and the run restarts from step 0. The queue stops at the first failed run (`CONTINUE_ON_FAIL=1` goes on). It first waits until no other `pilot.sh` runs and the GPU is free (polling every `WAIT_POLL` seconds, default 60). `--plan seeds45` also waits for the main queue and starts only when all 18 main runs have a `summary.txt` (`FORCE=1` skips that check).
- **Inspecting.** `--list` (plan and status), `--tags`, `--progress` (`progress.sh`) and `DRY_RUN=1` (print the commands, run nothing) work with either plan. `bash experiments/s3/progress.sh <tag> ...` works for any run.
- **Overrides.** Arguments after the step count are Hydra overrides for VeRL; the last value wins. `QURL_S` (1.5), `BASE_LR` (1e-6; R6 uses s × `BASE_LR`, so change the rate here, not with an lr override), `UAQ_MODEL` (default `$MODELS/qwen0.5b-instruct-uaq<s>`), `QURL_TIS_C` (2.0) and, for the queue, `STEPS` (435). Paths come from [common/env.sh](../common/env.sh) ([docs/environments.md](../../docs/environments.md#paths)).
- **Set by the launchers.** `pilot.sh` exports `QURL_REFIT_S3_COMPAT=1` (the INT8 refit logs per bucket and dumps layer 0's QKV codes at syncs 1-2, as the as-run extension `as_run/experiments/s3/qurl_verl/` did), `QURL_CLIP_NORM=fp32` (the single-GPU clip norm; it refuses several data-parallel ranks) and, for INT8 rollouts, `QURL_INT8_DUMP_DIR`. `arm.sh` exports `QURL_OPT` and `QURL_S`. Leave them as set to run what the paper's runs ran ([docs/frozen.md](../../docs/frozen.md)).
- **Other launchers.** [`experiments/rev/`](../rev/README.md) (X3, reruns with checkpoints; X5, the stall test) and [`experiments/e2/`](../e2/README.md) (a recorded R3 run) call `arm.sh` too. Their runs are written to `experiments/s3/results/<tag>/` and copied to their own results folders.

## Files

| File | What it is |
|---|---|
| `pilot.sh` | One run in QuRL's GSM8K setting, BF16 (`ARM=R1`) or QuRL INT8 (`ARM=R3`) rollouts; writes the run folder and its `summary.txt` |
| `arm.sh` | Arms R1-R6 of the UAQ experiment through `pilot.sh`; writes `arm.txt` |
| `uaq_queue.sh` | The registered runs back to back (`--plan main`, `--plan seeds45`), with the prerequisites and R5's gate |
| `progress.sh` | One line per run: step, step time, training score, mismatch k3, latest validations |
| `summarize_pilot.py` | A run's `summary.txt` from its `metrics.jsonl`: time per stage, score, validations, mismatch, TIS and ACR activity, projected run time |
| `h1_analysis.py` | **frozen**: the registered H1 test (R4 - R5; run with `--seeds 1 2 3 4 5`) and the R4 - R3 sensitivity contrast; `--self-test` |
| `h23_analysis.py` | **frozen**: the registered H2 and H3 tests, the simple effects R4 - R3, R2 - R1 and R6 - R3, and the exploratory collapse analyses (late accuracy below 10%); imports `h1_analysis.py`; `--self-test` |
| `int8_flip_rate.py` | Share of layer 0's Q/K/V INT8 codes that changed between syncs 1 and 2, against the rate predicted from each row's scale change; reads an `int8_dump/` (needs torch). Not used in the paper |

The frozen analyses must stay byte for byte as registered: their hashes are in `experiments/frozen.sha256`, and each report starts with the hash of the analysis that wrote it ([docs/frozen.md](../../docs/frozen.md)). Their docstrings and report headers cite the registration document, which is not part of this release; Appendix F of the paper summarizes it.

The scripts as they ran are in [`as_run/`](../../as_run/), under `experiments/s3/`. There, `qurl_verl/` is now `qurl.verl` (`qurl/src/qurl/verl/`), `make_uaq_checkpoint.py` is `python -m qurl.uaq`, `setup_verl.sh` is `experiments/common/setup.sh verl --critic-patch` and `setup.sh gsm8k`, `r5_check.py` and `r5_check.sh` are `experiments/common/r5_check.sh gsm8k`, `check_int8_dump.py` is `experiments/common/check_int8_dump.py`, and `uaq_seeds45.sh` is `uaq_queue.sh --plan seeds45`.

## Outputs

Each run writes `experiments/s3/results/<tag>/`:

| File | Content |
|---|---|
| `metrics.jsonl` | One line per step with every VeRL metric: validation `val-core/openai/gsm8k/acc/mean@1`, score `critic/score/mean`, mismatch `rollout_corr/k3_kl`, `actor/entropy`, `actor/grad_norm` (before clipping), `timing_s/*`; `actor/qurl/*` (TIS, ACR) with INT8 rollouts |
| `summary.txt` | `summarize_pilot.py`'s report |
| `env.txt` | Software stack (from `experiments/s3/env.txt`, which `setup.sh gsm8k` writes), GPU, arm, the exact VeRL command line, md5 sums of the `qurl` files |
| `arm.txt` | `arm.sh` runs: arm, `QURL_OPT`, s, base rate, `uaq.json` (R2, R4), the arm's overrides |
| `train.log`, `outputs/<date>/<time>/` | Console log; Hydra's resolved configuration (`.hydra/config.yaml`, `overrides.yaml`) and `main_ppo.log` |
| `int8_refit.txt` | INT8 rollouts: the refit's log lines (tensors re-quantized, synced dtype, vLLM's INT8 kernel) |
| `int8_dump/` | INT8 rollouts: layer 0's fused QKV codes and scales after syncs 1-2 (`.pt`), for `experiments/common/check_int8_dump.py` |

Also:

- `experiments/s3/results/r5_check/`: R5's gate: `R4`, `R4r` (the R4 repeat), `R5` and `R5o` (R5 with ordinary clipping), each with `run.json` and `params.pt`, their logs, `compare.txt`, and `PASS` or `FAIL`.
- `experiments/s3/results/h1_analysis.txt`, `h23_analysis.txt`: the analyses' reports (default `--out`).
- `$MODELS/qwen0.5b-instruct-uaq1.5` (R2, R4) and `$MODELS/qwen0.5b-instruct-uaq2` (R5's gate): the FP32 UAQ checkpoints, each with its `uaq.json`.
- `$DATA_ROOT/gsm8k/` and `experiments/s3/env.txt`: the data and the stack record that `setup.sh gsm8k` writes ([docs/data.md](../../docs/data.md)).

## Analysis

```bash
python experiments/s3/h1_analysis.py --self-test
python experiments/s3/h23_analysis.py --self-test
python experiments/s3/h1_analysis.py --seeds 1 2 3 4 5   # H1 and R4 - R3 -> experiments/s3/results/h1_analysis.txt
python experiments/s3/h23_analysis.py                    # H2, H3, simple effects, exploratory -> experiments/s3/results/h23_analysis.txt
python experiments/s3/summarize_pilot.py experiments/s3/results/<tag>     # one run's summary, as pilot.sh writes it
python experiments/common/check_int8_dump.py experiments/s3/results/<tag>/int8_dump --model <checkpoint the run started from>
python -P paper/figures/fig_s3_curves.py                 # the figure of the 22 runs (needs matplotlib)
```

Both analyses read the `uaq_<arm>_s<seed>` folders under `--results` (default `experiments/s3/results`) and write their report to `--out` (default: in that folder). The reported quantities:

- Section 6.4, Table "Registered tests and main contrasts": rows H1 and R4 - R3 from `h1_analysis.txt`, H2 and H3 from `h23_analysis.txt`. Rows T, C3, C1 and D come from X3 in [`experiments/rev/`](../rev/README.md) (Appendix C.7).
- Appendix F, Table "Every registered endpoint of H1-H3": every endpoint of the two reports.
- Appendix C.6, Table "The UAQ experiment by arm": the per-run late accuracy, final accuracy and mean k3 in the run table of `h23_analysis.txt`, averaged per arm.
- Appendix C.6, Figure "The 22 runs of the UAQ experiment": `paper/figures/fig_s3_curves.py` draws it from the `metrics.jsonl` of every `uaq_*` run in `experiments/s3/results/` (the validations every 29 steps, and `actor/entropy`, median over each 29-step epoch) and writes `fig_s3_curves.pdf` next to itself.
- The reproduction's accuracies at 1e-5 (Section 6.4): the last validation in the `summary.txt` of the two runs at 1e-5. The KL from the reference after 10 steps (Appendix C.6): `actor/reward_kl_penalty` at step 10 in the `metrics.jsonl` of the R1 pilot (1e-6) and of the R1 run at 1e-5.
- R5's gate (Appendix C.3): `experiments/s3/results/r5_check/compare.txt` (the gradient norms of each arm, and the share of identical elements per parameter group against R4).
- The INT8 refit (Appendix C.4): `check_int8_dump.py` on an INT8 run's `int8_dump/` checks that the codes after sync 1 equal an independent quantization of the starting weights (exit status 0 only then).
- No script in this folder prints the other descriptive numbers of Section 6.4 and Appendix C.6 (early stalls, k3 over windows of steps, entropy, clip activity, the gap between the BF16 and INT8 arms). They come from each run's `metrics.jsonl`; the gap follows from the per-run late accuracies in `h23_analysis.txt`. The stall test over 30 further seeds is X5 in [`experiments/rev/`](../rev/README.md).

Tests (no GPU; [docs/environments.md](../../docs/environments.md#tests), [tests/README.md](../tests/README.md)):

```bash
python -m pytest experiments/tests/test_frozen.py -k "h1_analysis or h23_analysis"
bash experiments/tests/shell/trace.sh s3_pilot_R1 s3_pilot_R3 s3_arm_R1 s3_arm_R2 s3_arm_R3 s3_arm_R4 s3_arm_R5 s3_arm_R6 \
  q_s3_list q_s3_dry q_s3_seeds45_list q_s3_seeds45_dry
```

- `test_frozen.py` checks the two frozen files' hashes against `experiments/frozen.sha256` and runs their `--self-test`.
- `trace.sh` runs the launchers and their as-run versions in [`as_run/`](../../as_run/) with a stand-in Python and compares the commands, VeRL command lines and environments they produce.
- The `qurl` package's tests ([qurl/README.md](../../qurl/README.md)) compare with the as-run code, bit for bit: the INT8 refit in this experiment's mode (`QURL_REFIT_S3_COMPAT=1`), the ACR loss, the R5 optimizer with the FP32 clip norm, and the UAQ checkpoint.
