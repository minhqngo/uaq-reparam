# e2: tracking and persistence on a recorded QuRL run

Does INT8 re-quantization at every weight sync follow the FP32 master weights as predicted in Section 5, "What re-quantization does to small updates"? One instrumented run of the GSM8K PPO experiment's QuRL INT8 arm R3 (seed 1, 435 steps) records the weights VeRL syncs into the INT8 rollout engine. Three frozen, pre-registered analyses test Assumption U and the tracking propositions on the models' BF16 checkpoints, on the recorded weights and in policy space, and two exploratory simulations study BF16 storage. The paper reports the outcome in Section 6.3 and Appendix C.5.

| | |
|---|---|
| **Paper** | Section 6.3, Tracking and persistence over a full run (Figure "The instrumented run"); Appendix C.5, Tracking and persistence run (Table "Pre-registered tests of the tracking theory"); Appendix F, Pre-registrations (paragraph "Tracking") |
| **Hardware** | One H100 NVL (94 GB): 4.5 h for the run, which writes about 35 GB of records (Appendix C.1, Table "Compute per experiment"). `e2_static.py`, `e2_dynamic.py` and the simulations run on a CPU; `e2_policy.py` uses the GPU if there is one |
| **Software** | venv `verl` (`setup.sh verl --critic-patch`): VeRL v0.9.1, vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.9.0, SDPA attention; the run records its stack in `env.txt`. The analyses run in the same venv; the simulations need only torch |

## How it works

- **The run.** `e2_run.sh` makes the GSM8K PPO queue's call for arm R3, `arm.sh R3 <tag> <steps> trainer.test_freq=29 data.seed=<seed> actor_rollout_ref.rollout.seed=<42+seed>`: the GSM8K PPO setup ([s3](../s3/README.md)) with QuRL's INT8 W8A8 rollout re-quantized at every sync, TIS (C = 2), ACR and actor learning rate 1e-6. It adds one Hydra override, `++actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=e2_dump.E2WorkerExtension`.
- **The tap.** `E2WorkerExtension` (`e2_dump.py`) subclasses `qurl.verl.int8_rollout.QuRLWorkerExtension`, which stays unchanged: it copies each synced bucket, then passes it to the INT8 refit. Sync k carries θ<sub>k−1</sub> (sync 1 is the checkpoint, sync 436 the weights after step 435). The weights arrive in FP32 (`int8_refit.txt` logs this and vLLM's CUTLASS INT8 kernel), so the dumps are what the rollout quantized. The extension saves:
  - the full FP32 state at syncs 1, 2, 3, 5, 9, 17, 33, 65, 66, 129, 257, 258, 435 and 436, about 2 GB each; the one-step pairs are 1-2, 2-3, 65-66, 257-258 and 435-436;
  - at every sync, 16 fixed rows (a random subset seeded by the tensor name) of each linear weight of layers 0, 6, 12, 18 and 23;
  - at each full-dump sync, layer 0's live INT8 Q/K/V codes and scales, to check the dumps against the engine.
- **Grid units**, with the rollout quantizer's arithmetic: Δ = row absmax × fl32(1/127), q = w/Δ, c = round(q), φ = q − c. Each row's absmax element is left out, and each sync has its own grid.
- **Pre-registered analyses** (frozen; each has a `--self-test` with known answers):
  - `e2_static.py` measures the decoder linear weights of Qwen2.5-0.5B-Instruct, Qwen2.5-Math-1.5B and Qwen2.5-Math-7B as published on the Hugging Face Hub, in BF16: phase uniformity per projection type, σ/Δ per row, and ν = η/Δ at η = 1e-6. It prints no verdicts; the rules below are applied to its table.
  - `e2_dynamic.py` reads the dumps: U at every full-dump sync, bounded lag, one-step capture (flip share, calibration slope, capture slope), persistence (variance ratio, Corr(φ<sub>k</sub>, φ<sub>0</sub>) against 1 − 6a(1 − a)), and RTN, stochastic rounding and error feedback on the row samples' path. It prints PASS or FAIL per rule.
  - `e2_policy.py` builds a probe set: 128 GSM8K training prompts (numpy seed 0), one response each sampled at temperature 1 from θ<sub>0</sub> (torch seed 0, at most 256 tokens), saved as `policy_probe.pt` next to the dump folder and reused. At every full dump it takes log π from an FP32 forward pass and log μ under W8A8 fake quantization, fits the OLS slope of Δlog μ on Δlog π, and prints PASS or FAIL per rule.
- **Exploratory** (not pre-registered): `bf16_lattice_sim.py` passes synthetic rows, stored in FP32 or BF16, through `e2_static.py`'s statistics; `bf16_update_sim.py` stores synthetic rows in BF16 or FP32, moves them by Adam on noise gradients (four updates per sync) and applies `e2_dynamic.py`'s statistics. Both import the frozen scripts read-only and are deterministic for a given torch version.

**Decision rules.** The reports label the rules with the registration's numbering; the paper numbers them differently.

| Label in the reports | Rule | Paper |
|---|---|---|
| U1 | share of \|φ\| ≥ 0.45 over 0.10, in [0.95, 1.05] (`e2_static.py`: per projection type and model; `e2_dynamic.py`: at every full-dump sync) | Assumption U (Section 5) |
| U2 | largest deviation of the 40 bin densities for codes \|c\| ≤ 15, at most 0.05 (likewise) | Assumption U |
| Lemma 1 | share of rows with σ/Δ < 1 (`e2_static.py`), against the bound in Appendix C.5's table | Lemma 3, When U holds (Appendix A) |
| P3 | max \|e<sub>k</sub> − e<sub>0</sub>\| / max(Δ<sub>k</sub>, Δ<sub>0</sub>) ≤ 1, at every full-dump sync after the first | Proposition 1, bounded lag |
| P4a, P4a′ | flip share over prediction, F/P in [0.90, 1.10]: all elements, for the pairs from sync 65 on (P4a); without sync 1's exact ties, for every pair (P4a′) | Proposition 2, one-step capture |
| P4b | calibration slope in [0.90, 1.10], every pair | Proposition 2 |
| P4c | capture slope in [0.95, 1.05], every pair | Proposition 2 |
| P6a | Var(φ<sub>k</sub>) / Var(φ<sub>0</sub>) in [0.98, 1.02] | Proposition 3, stationary but persistent error |
| P6b, P6c | Corr(φ<sub>k</sub>, φ<sub>0</sub>) within 0.05 of 1 − 6a(1 − a): per bin of a at the full dumps (P6b), along the row samples (P6c) | Proposition 3 |
| P7a | error feedback: \|Σ e\| ≤ Δ<sub>K</sub>/2 | Proposition 4, rollout-quantization schemes |
| P7b | stochastic rounding: rms partial sum over √(K/6) in [0.90, 1.10] | Proposition 4 |
| P5 | OLS slope of Δlog μ on Δlog π in [0.90, 1.10], for the cumulative pairs (1, s′) from s′ = 9 on and the pooled one-step pairs | Proposition 5, layer-level tracking (Appendix A), read in policy space |
| P5′ | the same slopes above 0.5: the rollout is not frozen | Proposition 5 |

Appendix C.5 of the paper states each rule with its result.

## Run it

After the environment setup ([docs/environments.md](../../docs/environments.md): `setup.sh verl --critic-patch`, then `setup.sh gsm8k`), on one otherwise idle GPU, from the repository root. The run records the dumps; the analyses then read them:

```bash
. experiments/common/env.sh          # PY_VERL and DATA_ROOT (defaults ~/venvs/verl/bin/python and ~/data)
bash experiments/e2/e2_run.sh e2_test 3                   # smoke test: 3 steps, full dumps at syncs 1-4 (~10 GB)
"$PY_VERL" experiments/e2/e2_check_dumps.py experiments/e2/results/e2_test/dumps
bash experiments/e2/e2_run.sh e2_r3_s1                    # the run: 435 steps, seed 1 (~35 GB)
D=experiments/e2/results/e2_r3_s1
"$PY_VERL" experiments/e2/e2_check_dumps.py $D/dumps      # last line: ALL CHECKS PASSED
"$PY_VERL" experiments/e2/e2_dynamic.py $D/dumps --out $D/dynamic.txt --json $D/dynamic.json
"$PY_VERL" experiments/e2/e2_policy.py $D/dumps --data "$DATA_ROOT/gsm8k/train.parquet" \
  --out $D/policy.txt --json $D/policy.json
```

The static analysis and the simulations need no run (CPU):

```bash
R=experiments/e2/results; mkdir -p $R
"$PY_VERL" experiments/e2/e2_static.py Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-Math-1.5B Qwen/Qwen2.5-Math-7B \
  --out $R/static.txt --json $R/static.json             # downloads the three checkpoints (no Hub revision is pinned)
"$PY_VERL" experiments/e2/bf16_lattice_sim.py --out $R/bf16_lattice_sim.txt   # about 1 min
"$PY_VERL" experiments/e2/bf16_update_sim.py --out $R/bf16_update_sim.txt     # about 5 min
```

- **Tags.** `e2_run.sh <tag> [steps]` refuses a tag whose results folder exists in `experiments/e2/results/` or `experiments/s3/results/`, so it cannot resume. It has no `DRY_RUN` or `FORCE`. It also refuses to start while the GPU has a compute process, or with less free disk than 2 GB per full dump, 4 MB per sync and 5 GB of margin. The figure script below reads the tag `e2_r3_s1`.
- **Settings.** `SEED` (default 1) sets `data.seed` and the rollout seed 42 + `SEED`. `QURL_E2_FULL_SYNCS` (default: the 14 syncs above for 435 or more steps, every sync for a shorter run), `QURL_E2_ROW_LAYERS` (0,6,12,18,23) and `QURL_E2_ROWS` (16) change what is recorded.
- **Set or read by the launchers.** `QURL_E2_DIR` (`e2_run.sh`: the dump folder; without it the extension is plain `QuRLWorkerExtension`); `QURL_REFIT_S3_COMPAT=1` and `QURL_CLIP_NORM=fp32` (`s3/pilot.sh`: the GSM8K PPO runs' single-GPU refit log and clip norm); `QURL_TIS_C` (default 2.0) and `BASE_LR` (default 1e-6), read by `s3/pilot.sh` and `s3/arm.sh`. `e2_run.sh` puts `experiments/e2` on `PYTHONPATH` so that vLLM's workers import `e2_dump`.
- **Progress:** `bash experiments/s3/progress.sh <tag>`.
- **Probe set.** `e2_policy.py` samples it on its first call and saves it as `policy_probe.pt` next to the dump folder; later calls reuse it. A new probe set changes its numbers.

## Files

| File | What it does |
|---|---|
| `e2_run.sh` | Launches the run through `s3/arm.sh` with E2's extension; checks disk and GPU; copies the small run files next to the dumps |
| `e2_dump.py` | `E2WorkerExtension`: `qurl.verl`'s INT8 refit plus the taps that write the dumps (`QURL_E2_*` settings) |
| `e2_check_dumps.py` | Checks a dump folder: same tensor names at every full sync, FP32 linear weights, live layer-0 codes and scales equal to `qurl.quant.quantize_rows` of the dump, row samples equal to rows of the full dump |
| `test_e2_dump.py` | CPU test of `e2_dump.py` with the real INT8 refit in the GSM8K PPO runs' mode and a fake vLLM model (needs the `verl` venv) |
| `e2_static.py` | **frozen**. Static analysis of the models' checkpoints |
| `e2_dynamic.py` | **frozen**. Weight-space analysis of the dumps |
| `e2_policy.py` | **frozen**. Policy-space analysis of the full dumps |
| `bf16_lattice_sim.py` | Exploratory simulation: BF16 storage and the static phase statistics |
| `bf16_update_sim.py` | Exploratory simulation: BF16 storage and the capture of the first updates |

The frozen scripts are kept byte for byte ([docs/frozen.md](../../docs/frozen.md)): their docstrings use the registration's rule numbering and cite a document that is not part of this release; `e2_static.py` and `e2_policy.py` name the quantizer `qurl_verl.int8_rollout.quantize_rows`, now `qurl.quant.quantize_rows`; and `e2_policy.py`'s default `--data` is `~/data/gsm8k/train.parquet`, so pass `--data` when `DATA_ROOT` differs.

## Outputs

Under `experiments/e2/results/`:

| Path | Contents |
|---|---|
| `<tag>/dumps/full/sync{k:04d}_b{b:02d}.pt`, `sync{k:04d}_live_qkv0.pt` | full FP32 states per received bucket; layer 0's live INT8 codes and scales |
| `<tag>/dumps/rows/index.pt`, `sync{k:04d}_b{b:02d}.pt` | the sampled row indices; the row samples of every sync |
| `<tag>/e2_run.txt`, `e2_dump.txt` | the run's settings, disk check and code md5 sums; the extension's log line per bucket |
| `<tag>/metrics.jsonl`, `summary.txt`, `env.txt`, `arm.txt`, `int8_refit.txt` | copies of the RL run's files |
| `<tag>/dynamic.{txt,json}`, `policy.{txt,json}` | the two analyses' reports and data (commands above) |
| `<tag>/policy_probe.pt` | the probe set |
| `static.{txt,json}` | the static analysis |
| `bf16_lattice_sim.txt`, `bf16_update_sim.txt` | the simulations |

The RL run itself writes the GSM8K PPO layout in `experiments/s3/results/<tag>/` (`train.log`, Hydra outputs, `int8_dump/`; [s3](../s3/README.md)). The revision job X2 (`experiments/rev/x2_e2dumps.sh`) rebuilds each full dump of a 435-step run as a model and scores it in BF16 and INT8 ([rev](../rev/README.md)).

## Analysis

The commands under Run it write every report. What the paper takes from them:

- **Table "Pre-registered tests of the tracking theory"** (Appendix C.5). Checkpoint rows: `static.txt`, columns `boundary/U` (U1), `dev |c|<=15` (U2) and `rows s/D<1` (Lemma 3's condition), over 7 projection types × 3 models. Master-weight rows: the block "Decision rules (pre-registered)" of `dynamic.txt`, one PASS or FAIL line per rule and sync or pair (88 lines for the 435-step run). Policy-space rows: the same block of `policy.txt` (22 lines).
- **Section 6.3.** In `dynamic.txt`: the capture slopes of the five one-step pairs (column `capture`), the row samples' correlation against its prediction at the last sync (line P6c) and the partial sums of RTN, stochastic rounding and error feedback in units of the first Δ (line P7). In `policy.txt`: the cumulative slope over the whole run (pair 1-436) and the probe tokens' mismatch by sync (line "mean |log mu - log pi| by sync").
- **Figure "The instrumented run".** `python -P paper/figures/fig_e2.py` (needs matplotlib) draws it from `experiments/e2/results/e2_r3_s1/dynamic.json` (the binned correlations and the capture slopes) and `experiments/e2/results/bf16_update_sim.txt` (the simulated capture slopes), into `paper/figures/fig_e2.pdf`.
- **Late accuracy** (Appendix C.5): the mean of VeRL's validations at steps 319-435 (`val-core/openai/gsm8k/acc/mean@1`, listed in the run's `summary.txt`). The paper compares it with the GSM8K PPO experiment's R3 run with seed 1, which has no tap ([s3](../s3/README.md)).
- **Tests.** `experiments/tests/test_frozen.py` checks the three frozen analyses against `experiments/frozen.sha256` and runs their `--self-test`s (numpy and torch; transformers for `e2_policy.py`). `bash experiments/tests/shell/trace.sh e2_run` traces `e2_run.sh` against its as-run version in [`as_run/`](../../as_run/); the expected difference (`experiments/tests/shell/expected/e2_run.diff`) is the move from `s3/qurl_verl` to the `qurl` package (module names, `PYTHONPATH`, how the INT8 overrides are made) and the variables now set explicitly. `"$PY_VERL" experiments/e2/test_e2_dump.py` is run by hand and prints `ALL PASS`.
