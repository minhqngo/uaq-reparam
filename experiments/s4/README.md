# s4: UAQ in QuRL's DAPO setting at 1.5B and 7B

QuRL's UAQ ablation trains Qwen2.5-Math-7B with DAPO. This experiment repeats that setting on eight H100s, at 7B and at 1.5B, with arms R3-R6 and INT8 W8A8 rollouts re-quantized at every weight sync, and runs two pre-registered tests. M1 tests the mechanism: by Theorem 2 and the capture proposition (Section 5), over steps 1-20 R4 (UAQ) and R5 (matched optimizer settings, quantizer untouched) change 1.5 times as many Q/K/V codes per sync as R3 and as many elsewhere, and R6 1.5 times as many everywhere. M2 tests QuRL's claim that UAQ reduces the rollout-trainer mismatch k3. The paper reports the experiment in Section 7, "UAQ in QuRL's setting: DAPO at 1.5B and 7B", with details in Appendix D and the registration in Appendix F.

| | |
|---|---|
| **Paper** | Section 7, Table "Registered tests in QuRL's DAPO setting"; Appendix D, "DAPO in QuRL's setting: details and additional results" (settings table; Tables "Final checkpoints of the DAPO runs, evaluated in BF16" and "Every registered descriptive difference of Section 7"); registration in Appendix F, "Pre-registrations" (paragraph "DAPO") |
| **Hardware** | 8 × H100 SXM 80 GB in one node (NVLink). 200-step run: 19.4-26.8 h at 7B, 10.2-10.7 h at 1.5B; 25-step run: about 2.4 h at 7B, 1.4 h at 1.5B (Appendix C.1, Table "Compute per experiment"); the gates about 7 h. About 800 GB of disk for checkpoints and merged models |
| **Software** | `$VENVS/verl` from `setup.sh verl --nccl-no-ib --flash-attn build`: VeRL v0.9.1 with its lock (vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.9.0) and flash-attn 2.8.3 built for SM90; NVIDIA driver branch 580 and CUDA 13.0 toolkit (`bootstrap_node.sh`). The frozen analyses need only Python's standard library |

## How it works

- **Arms** ([common/verl.sh](../common/verl.sh), `qurl_arm`; as in Section 6.4 and [s3](../s3/README.md)), s = 1.5, seed 1 in every arm (`data.seed=1` fixes the prompt order, rollout seed 43):
  - R3: QuRL's INT8 W8A8 rollout, re-quantized from the FP32 weights at every sync (`qurl.verl`), token-level TIS with C = 2, and ACR.
  - R4: R3 from the FP32 UAQ checkpoint (W_QKV / s, attention input-norm gain × s; `python -m qurl.uaq`).
  - R5: R3 with Theorem 2(b)-(c) instead of UAQ (`QURL_OPT=r5`): Q/K/V weights at lr sη, Adam ε/s, weight decay λ/s; input-norm gains at η/s, sε, sλ; clip norm on (s·g_W, g_γ/s, g_rest).
  - R6: R3 with the learning rate × s. All arms run `qurl.verl`'s optimizer and clipping code.
- **Training** (`run.sh`): VeRL's DAPO recipe for Qwen2.5-Math-7B (`dapo/test_dapo_7b_math.sh` in verl-recipe), whose values match QuRL's stated ones. GRPO; 512 prompts × 16 responses per step, mini-batches of 32 prompts (16 updates per step); AdamW, lr 1e-6 after 10 warm-up steps (0 at step 1), weight decay 0.1, gradient clip 1.0, FP32 master weights, FSDP2 over 8 GPUs; clip 0.2/0.28, token-mean loss, no KL, no entropy bonus, no dynamic sampling; prompts ≤ 2,048 and responses ≤ 8,192 tokens, context raised to 32,768, overlong penalty over the last 4,096 tokens. Reward: VeRL's DAPO rule (the `Answer:` line, else `\boxed{}`). Rollouts: vLLM, one replica per GPU, temperature 1.
- **Data** (`prepare_data.py`, from the Hugging Face datasets `BytedTsinghua-SIA/DAPO-Math-17k`, `BytedTsinghua-SIA/AIME-2024`, `HuggingFaceH4/MATH-500`): DAPO-Math-17k without duplicates (1,791,700 rows, 17,398 distinct problems, 7 with conflicting answers dropped: 17,391); AIME 2024 (30 problems, and × 32 for validation); MATH-500 in the DAPO prompt wording.
- **Code-flip log** (`e3_int8.jsonl`, written by one replica): per sync, layer and projection, the share of INT8 codes changed since the previous sync, the rows whose scale changed and the quantization error; the capture proposition's predicted flip share for Q/K/V of three layers; the ties (weights within 1e-4 grid steps of a rounding boundary at the attempt's first sync) and their flips. Sync 1 carries the starting weights (validation before training adds no sync), so syncs 2-21 are the updates of steps 1-20.
- **Runs.** 25-step runs `s4m_<size>_<arm>_s1`: no validation, checkpoints or evaluation (M1 and early M2). 200-step runs `s4_<size>_<arm>_s1`: AIME 2024 × 32 validation with the rollout engine before training and every 20 steps, checkpoints every 20 steps, then `finish.sh`: merge the final checkpoint (VeRL's merger stores BF16), `eval.py`, delete the FSDP checkpoints.
- **Final evaluation** (`eval.py`): the merged model in BF16, one vLLM engine per GPU: AIME 2024 Avg@32 and greedy, MATH-500 Avg@4 and greedy; temperature 1, top-p 0.7, up to 8,192 tokens; the training reward's rule. `eval.json` keeps per-problem accuracies.
- **Gates** (`gates.sh`): G1 records the GPUs, attention, node checks and frozen hashes; G2 packed attention (`test_packed_attn.py`); G3 R5's exactness at s = 2 on all GPUs, 1.5B and 7B (`common/r5_check.sh dapo`); G4 the two R3 25-step runs, with the INT8 dump check (`common/check_int8_dump.py`), refit coverage, plausible flip shares and the tie log; G5 projected hours (`results/gates/hours.txt`: 1.25 × 200 × the median step time + 2 h per 200-step run, 1.1 × the measured time per 25-step run); G6 the base models (step 0). `results/gates/PASSED` is written when G2-G4 pass.
- **Queue** (`queue.sh`), in priority order: 25-step 1.5B R4, R5, R6 and 7B R6, R4, R5; 200-step 7B R4 and R5, 7B R3, 7B R6, 1.5B R4 and R5, 1.5B R3. The two R3 25-step runs come from G4; R6 has no 200-step run at 1.5B.
- **Analysis plan** (`s4_analysis.py`, **frozen**). A 200-step run counts when all steps are logged and `eval.json` exists, a 25-step run when its flip window is complete; nothing is excluded for its outcome. Flip windows come from the first attempt that starts at step 0.
  - M1: flip-share ratios over syncs 2-21, pooled over layers and weighted by code counts; each arm's 200-step run if its window is complete, else its 25-step run. Predicted: for Q/K/V, R4/R3 = R5/R3 = R6/R3 = 1.5 and R4/R5 = 1; for the other projections, R4/R3 = R5/R3 = 1, R6/R3 = 1.5 and R4/R5 = 1. A ratio is "consistent" within [1.35, 1.65] where 1.5 is predicted, [0.90, 1.10] where 1 is predicted against R3, and [0.95, 1.05] for R4/R5. R4/R5 is decisive, since R5 never touches the quantizer.
  - M2: k3 ratio R4/R3 over steps 1-20 (M1's sources) and 1-200 (200-step runs): "reduced" below 0.80, "not meaningfully changed" in [0.80, 1.25], "increased" above. QuRL's account predicts a reduction, Theorem 1 none.
  - Descriptive: R4 - R5, R4 - R3 and R6 - R3 on MATH-500 Avg@4, AIME 2024 Avg@32, greedy, reward AUC and early reward; for MATH-500 and AIME also a paired bootstrap over problems (10,000 resamples, seed 0; evaluation noise only). Exploratory: a run "stalled" if its mean score over steps 181-200 is below that over steps 1-10.
  - Addendum (`s4_m1_ties.py`, **frozen**): M1 with each sync's flips counted only outside the run's ties, reported next to M1 with M1's bands. It is exploratory: M1's verdicts stand.

  The frozen files' docstrings cite this plan as "experiments/s4/README.md, 'Analysis plan'"; Appendix F of the paper gives the registration.

## Run it

After the DAPO setup in [docs/environments.md](../../docs/environments.md) (`setup.sh verl --nccl-no-ib --flash-attn build`, then `setup.sh s4`), from the repository root:

```bash
bash experiments/s4/gates.sh > experiments/s4/gates.log 2>&1    # G1-G6, about 7 h
bash experiments/s4/queue.sh > experiments/s4/queue.log 2>&1    # every run of the plan, one at a time on 8 GPUs
bash experiments/s4/queue.sh --list       # the plan and each run's status
bash experiments/s4/queue.sh --progress   # one line per run: step, step time, score, k3, validation, evaluation
# one run by hand, as the queue runs it (a 25-step run, then a 200-step run); the analyses read these tags
SEED=1 NO_FINISH=1 VAL_EVERY=-1 VAL_BEFORE=False SAVE_EVERY=-1 bash experiments/s4/run.sh 7b R4 s4m_7b_R4_s1 25
SEED=1 bash experiments/s4/run.sh 7b R4 s4_7b_R4_s1 200
```

- **Fresh node.** Without an NVIDIA driver, run `bash experiments/s4/bootstrap_node.sh` first (sudo; exit 3 means reboot and run it again). `END="<date>" bash experiments/s4/day1.sh` chains the setup, the gates and the queue, unattended; it stops before the queue if the setup or the gates fail, or if G5 projects more than 45 h per 200-step 7B run.
- **Disk.** `setup.sh s4` warns below 800 GB free for checkpoints. A 200-step run keeps one FSDP checkpoint (about 90 GB at 7B) until its evaluation.
- **Resuming.** Run the same command again. A 200-step run resumes from its latest checkpoint and keeps the earlier attempt's logs as `metrics.partN.jsonl` and `train.partN.log`; a 25-step run has no checkpoint and starts again. `bash experiments/s4/finish.sh <size> <tag>` redoes a failed merge or evaluation (it keeps an existing merged model). `gates.sh` skips passed gates; a failed gate stops it. `queue.sh` needs `results/gates/PASSED`, skips finished runs, retries a failed run once, then marks it `FAILED`; its watchdog stops a run that writes nothing for 60 min (`WATCH_MIN`, 0 = off).
- **Overrides** (environment). `run.sh`: `SEED` (1), `QURL_S` (1.5), `BASE_LR` (1e-6), `NGPU` (8), `MAX_PROMPT`, `MAX_RESPONSE`, `OVERLONG`, `CONTEXT` (2048, 8192, 4096, 32768), `VAL_EVERY`, `SAVE_EVERY` (20), `VAL_BEFORE` (True), `QURL_TIS_C` (2.0), `DUMP=1` (INT8 test dump), `E3=0` (no flip log), `NO_FINISH=1`, `CKPT_ROOT` (`experiments/s4/ckpt`), `DATA_DIR`; Hydra overrides after the step count. `finish.sh`: `KEEP_CKPT=1`, `EVAL_ARGS`. `queue.sh`: `END` (a run starts only if projected to end `BUFFER_H` hours, default 6, before it; projections from `results/gates/hours.txt` or `HOURS_*`), `FORCE=1` (start without `results/gates/PASSED`), `DRY_RUN=1` (print the decisions; with `END`, on a simulated clock), `STOP_ON_FAIL=1`.
- **Set by `run.sh`.** `QURL_CLIP_NORM=fp64` (every arm's clip norm summed in float64 over all GPUs) and `QURL_REFIT_S3_COMPAT` unset (the multi-GPU INT8 refit): `qurl.verl`'s defaults. `QURL_RUN_ATTEMPT` and `QURL_START_STEP` mark each attempt in the flip log. The trainer uses flash-attn when it imports, else SDPA with smaller token budgets.
- **Outputs.** Each run writes `experiments/s4/results/<tag>/`; checkpoints and merged models go to `$CKPT_ROOT/<tag>/` (see Outputs).

## Files

| File | What it is |
|---|---|
| ***The experiment*** | |
| `run.sh` | one run: `<size> <arm> <tag> [steps] [overrides]`; training, `summary.txt`, then `finish.sh` for a 200-step run |
| `finish.sh` | `<size> <tag>`: merge the final checkpoint (BF16), evaluate it, delete the FSDP checkpoints |
| `eval.py` | final evaluation in BF16: AIME 2024 Avg@32, MATH-500 Avg@4, both greedy too; writes `eval.json` |
| `prepare_data.py` | DAPO-Math-17k, AIME 2024 (× 1, × 32) and MATH-500 into `$DATA_ROOT/s4` (`setup.sh s4` runs it) |
| `queue.sh` | the plan in priority order; `--list`, `--progress`, `--tags`; `END`, `DRY_RUN`, `FORCE` |
| `gates.sh` | gates G1-G6 before the queue |
| `summarize.py` | one run's `summary.txt`, the `--progress` line, and G5's step times |
| `s4_analysis.py` | **frozen**: the registered analysis (M1, M2, descriptive contrasts); `--self-test` |
| `s4_analysis.sha256` | its frozen hash; G1 checks it (a mismatch is logged as a warning) |
| `s4_m1_ties.py` | **frozen**: the registered addendum, M1 without the ties; imports `s4_analysis.py`; `--self-test` |
| `s4_m1_ties.sha256` | its frozen hash; G1 checks it (a mismatch is logged as a warning) |
| `s4_mblock_explore.py` | exploratory: the 25-step runs alone, M1 and the addendum over steps 11-20 and step by step, the ties' flips per arm, k3 step by step, the 200-step and 25-step 7B R4 runs compared |
| `sim_bf16_window.py` | exploratory CPU simulation (torch) of BF16 storage in M1's window, importing the frozen `e2/e2_dynamic.py`; prints its results (`--out` also writes them to a file) |
| ***Checks*** | |
| `test_packed_attn.py` | gate G2: VeRL's packed forward gives the same log-probs as one sequence at a time |
| `check_node.py` | the GPUs under load: memory, BF16 and INT8 matmuls, pinned copies, NCCL collectives (`setup.sh s4`, G1) |
| `nccl_test.py` | minimal NCCL all-reduce, all-gather and reduce-scatter check, run by torchrun |
| ***Node operations*** (preparing and running the 8-GPU node; not needed to compute the results) | |
| `bootstrap_node.sh` | a fresh Ubuntu 24.04 node: NVIDIA driver, Fabric Manager, CUDA 13.0 toolkit, storage, checks; needs sudo |
| `day1.sh` | setup, gates and queue in one unattended chain (`END` required) |
| `watchdog.sh` | sourced by `queue.sh`: stops a run that writes no file for 60 min (or 3 × its longest step) |
| `waiter.sh` | restarts the queue with a new `END` once the running queue exits |
| `nccl_diag.sh`, `nccl_diag2.sh` | NCCL diagnostics: the system facts NCCL depends on, then `nccl_test.py` with one NCCL feature or start-up option off at a time |
| `shakeout.sh` | a rehearsal on one GPU at 1.5B: setup, G2, G3, a 2-step R3 run with merge and evaluation, G4's checks; not reported |
| `laptop_smoke.sh` | the loop at tiny scale on one 12 GB GPU (Qwen2.5-0.5B-Instruct on GSM8K); a development test, not reported |

The scripts as they ran are in [`as_run/`](../../as_run/), under `experiments/s4/`. There, `qurl_verl/` (`r5_optim.py`, `int8_rollout.py`, `acr.py`) is now `qurl.verl` (`qurl/src/qurl/verl/`), `make_uaq_checkpoint.py` is `python -m qurl.uaq`, `setup_s4.sh` is `experiments/common/setup.sh` (`verl --nccl-no-ib --flash-attn build`, then `s4`), `r5_check_mp.py` and `r5_check_mp.sh` are `experiments/common/r5_check.sh dapo <size>`, `check_int8_dump.py` is `experiments/common/check_int8_dump.py`, and `test_clip_mp.py` is `qurl/tests/test_optim_mp.py`.

## Outputs

- `experiments/s4/results/<tag>/`, per run: `env.txt` (software stack, VeRL command line, code checksums), `arm.txt`, `metrics.jsonl` (+ `metrics.partN.jsonl`), `train.log` (+ `train.partN.log`), `e3_int8.jsonl` (the code-flip log), `int8_refit.txt`, `summary.txt`, `eval.json` (200-step runs), `int8_dump/` (G4, or `DUMP=1`), Hydra's `outputs/`, `WATCHDOG` or `FAILED` markers.
- `experiments/s4/results/base_<size>/`: `eval.json` and `eval.log` of the base models (G6). `results/gates/`: `summary.txt`, `hours.txt`, `PASSED`, `packed_attn.txt`, `r5_check_<size>/`, `int8_dump_<size>.txt` (and `queue_dry_run.txt` from `day1.sh`). `results/node/`: `bootstrap.txt`, `check_node.txt`, and the NCCL diagnostics' logs in `nccl_diag/`.
- `$CKPT_ROOT/<tag>/` (default `experiments/s4/ckpt/`): FSDP checkpoints (deleted after the evaluation unless `KEEP_CKPT=1`) and the merged BF16 model `hf_step<N>`; R4's is in UAQ coordinates, the same function.
- `experiments/s4/env.txt` (`setup.sh s4`): the stack, `~/.nccl.conf` and the data counts; every run copies it into its `env.txt`. `$DATA_ROOT/s4/`: the parquet files and `data.json` ([docs/data.md](../../docs/data.md)). `$MODELS/qwen2.5-math-<size>-uaq<s>`: the FP32 UAQ checkpoints (s = 1.5 for R4, s = 2 for G3).
- Reports: `results/s4_analysis.txt`, `results/s4_m1_ties.txt`, `results/s4_mblock_explore.txt` (default `--out`).

## Analysis

```bash
python experiments/s4/s4_analysis.py --self-test
python experiments/s4/s4_m1_ties.py --self-test
python experiments/s4/s4_analysis.py          # M1, M2, descriptive -> experiments/s4/results/s4_analysis.txt
python experiments/s4/s4_m1_ties.py           # M1 without the ties -> experiments/s4/results/s4_m1_ties.txt
python experiments/s4/s4_mblock_explore.py    # exploratory -> experiments/s4/results/s4_mblock_explore.txt
python experiments/s4/summarize.py experiments/s4/results/<tag>    # one run
```

The three analyses read the runs by the plan's tags under `--results` (default `experiments/s4/results`) and write their report to `--out`; like `summarize.py`, they need only Python's standard library. The two frozen analyses' reports start with their SHA-256. The reported quantities:

- Section 7, Table "Registered tests in QuRL's DAPO setting": the M1 and M2 ratios and verdicts in `s4_analysis.txt`. Its R5/R3 rows (no verdict) follow from the run table's `k3_early` (M1's sources) and `k3` (200-step runs) columns.
- The ratios without the ties (the table's caption and Appendix D): `s4_m1_ties.txt`.
- Appendix D, Table "Final checkpoints of the DAPO runs, evaluated in BF16": the run table's `aime` (AIME 2024 Avg@32) and `math` (MATH-500 Avg@4) columns, from each run's `eval.json`; the base models' scores are the `base <size> (step 0)` lines, from `results/base_<size>/eval.json`.
- Appendix D, Table "Every registered descriptive difference of Section 7": the descriptive section of `s4_analysis.txt` (differences in MATH-500 Avg@4, AIME 2024 Avg@32, the greedy scores, reward AUC and early reward, with bootstrap intervals over problems for MATH-500 and AIME). The greedy scores in its caption: the run table's `math_g` and `aime_g` columns, and `greedy` in the base models' `eval.json`. The exploratory stall rule: `(stalled)` in the run table.
- Appendix D, the 25-step runs alone and the differences between two runs of one arm: `s4_mblock_explore.txt` (the 25-step runs' M1 ratios and mismatch ratios; the two 7B R4 runs compared), and ratios of the `flip_qkv`, `flip_oth` and `k3_early` columns of two runs in the run table of `s4_analysis.txt`.
- The instability episodes and other per-step descriptions in Appendix D: each run's `metrics.jsonl` (mismatch `rollout_corr/k3_kl`, score `critic/score/mean`, response length, validations); `summarize.py` prints a run's summary.

Tests (no GPU; [docs/environments.md](../../docs/environments.md#tests), [tests/README.md](../tests/README.md)):

```bash
python -m pytest experiments/tests/test_frozen.py -k "s4_analysis or s4_m1_ties"
bash experiments/tests/shell/trace.sh s4_run_7b_R1 s4_run_7b_R3 s4_run_7b_R4 s4_run_7b_R5 s4_run_7b_R6 s4_run_1.5b_R4 \
  q_s4_list q_s4_dry
```

- `test_frozen.py` checks both frozen files' hashes against `experiments/frozen.sha256`, their pins in `s4_analysis.sha256` and `s4_m1_ties.sha256`, and their `--self-test`.
- `trace.sh` runs `run.sh` and `queue.sh` and their as-run versions in [`as_run/`](../../as_run/) with a stand-in Python and compares the commands, VeRL command lines and environments they produce.
- The `qurl` package's tests ([qurl/README.md](../../qurl/README.md)) compare with the as-run code, bit for bit: the INT8 refit in its default (multi-GPU) mode, the ACR loss, the R5 optimizer with the float64 clip norm, and the UAQ checkpoints; the code-flip log only on a GPU. `qurl/tests/test_optim_mp.py` runs the multi-process clip norm with 1-3 processes. The reorganized code's 8-GPU paths are covered only by these CPU tests ([docs/frozen.md](../../docs/frozen.md)).
