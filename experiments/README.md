# Experiments

One folder per experiment. Folder names are the experiments' working names; they stay because frozen analyses find each other by relative path ([docs/frozen.md](../docs/frozen.md)).

| Folder | Experiment | Paper | Run with | Analysis | GPUs |
|---|---|---|---|---|---|
| [`h100/`](h100/README.md) | rollout invariance: original vs UAQ checkpoints on vLLM's INT8 and FP8 kernels, 0.5B-7B | Section 6.1, Appendix C.2 | `s1_run.sh`, `repeat_fp8.sh` | `analyze_s1.py` (frozen), `e0/analyze_e0.py` | 1 |
| [`e0/`](e0/README.md) | the rollout tests' scorer and checkpoint scripts; an earlier run of the same test, not used by the paper | (Section 6.1's tools) | used by `h100/`, `rev/` X6, X7 and `qkv/` | `analyze_e0.py` | 1 |
| [`s2/`](s2/README.md) | exact training loop: R5 reproduces UAQ bit for bit | Section 6.2, Appendix C.3 | `s2_run.sh` (loop `s2_train.py`, frozen) | `s2_compare.py` | 1 |
| [`e2/`](e2/README.md) | tracking and persistence over one recorded INT8 run | Section 6.3, Appendix C.5 | `e2_run.sh` | `e2_static.py`, `e2_dynamic.py`, `e2_policy.py` (frozen) | 1 |
| [`s3/`](s3/README.md) | GSM8K PPO in VeRL: a reproduction attempt and the pre-registered UAQ experiment (arms R1-R6, H1-H3) | Section 6.4, Appendices C.6, F | `uaq_queue.sh`, `arm.sh`, `pilot.sh` | `h1_analysis.py`, `h23_analysis.py` (frozen), `summarize_pilot.py` | 1 |
| [`rev/`](rev/README.md) | seven later jobs X1-X7: scoring split, rounding test, stall test, re-rounding draws, vLLM 0.24 repeat | Sections 6.1, 6.2, 6.4; Appendices C.2, C.3, C.6, C.7 | `queue.sh` (one job script each) | `x3_analysis.py` ... `x7_analysis.py` (frozen) | 1 |
| [`s4/`](s4/README.md) | QuRL's DAPO setting at 1.5B and 7B, arms R3-R6, tests M1 and M2 | Section 7, Appendix D | `queue.sh`, `run.sh`, `gates.sh` | `s4_analysis.py`, `s4_m1_ties.py` (frozen) | 8 |
| [`qkv/`](qkv/README.md) | rollout invariance with INT8 on the Q/K/V weights alone (pre-registered), with an eager-mode follow-up at s = 2 | Section 6.1, Appendices C.2, F | `qkv_run.sh`, `eager_run.sh` | `qkv_analysis.py`, `eager_analysis.py` (frozen) | 1 |

The arms, used across experiments: R1 BF16 rollouts; R2 R1 with UAQ; R3 QuRL's INT8 rollouts (re-quantized at every sync, TIS, ACR); R4 R3 with UAQ; R5 R3 with Theorem 2(b)-(c)'s matched optimizer settings instead of UAQ; R6 R3 with the global learning rate times s.

## Shared code

- **The `qurl` package** ([`qurl/`](../qurl/README.md)): the INT8 quantizer (`qurl.quant`), the INT8 W8A8 rollout format (`qurl.int8_w8a8`), the TIS + ACR loss (`qurl.loss`), the R5 optimizer settings and clipping rule (`qurl.optim`), UAQ checkpoints (`python -m qurl.uaq`), and the VeRL extension (`qurl.verl`: the loss and optimizer plug-ins and the vLLM worker extension that re-quantizes the INT8 weights at every sync).
- **[`common/`](common)**:

| File | What it does |
|---|---|
| `env.sh` | paths for every script: this checkout, the package, the environments, data, models ([docs/environments.md](../docs/environments.md#paths)) |
| `lib.sh` | shell helpers: logging, `DRY_RUN`, waiting for a free GPU, run status, the rollout tests' scorer call |
| `verl.sh` | the RL arms' settings (`qurl_arm`) and the INT8 rollout's VeRL overrides (`int8_overrides`) |
| `setup.sh` | builds the environments, VeRL and the data (`venvs`, `verl`, `gsm8k`, `s4`) |
| `r5_check.sh`, `r5_check.py` | R5's exactness check in VeRL's actor: R5 and an R4 repeat must be bit-identical to R4, and R5 with ordinary clipping must differ; `gsm8k` (one GPU, GSM8K PPO's batch) or `dapo <size>` (every GPU, DAPO's batch) |
| `check_int8_dump.py` | checks an INT8 test dump: the rollout engine's codes and scales equal an independent quantization of the synced weights |

## Conventions

- Run scripts from the repository root: `bash experiments/<folder>/<script> ...`. Paths come from `common/env.sh`; override them with environment variables.
- Results go to `experiments/<folder>/results/<tag>/`. Each RL run writes `env.txt` (software stack), `arm.txt` (arm settings), `metrics.jsonl`, `train.log` and `summary.txt`.
- Runs and queues are resumable: finished work is skipped, and each script's header says how it treats unfinished work (the GSM8K queues move an unfinished run's folder aside to `<tag>.incomplete.<time>` and start it again; the DAPO queue retries a failed full run from its last checkpoint and restarts a 25-step run). Queues print their plan with `--list`, and `DRY_RUN=1` prints every command without running it.
- Each folder's `README.md` explains how to run the experiment and compute its results.

## Tests

[`tests/`](tests/README.md) checks the frozen files (`test_frozen.py`) and compares every launcher with its as-run version (`shell/trace.sh`). See [docs/environments.md](../docs/environments.md#tests) for the commands and [docs/frozen.md](../docs/frozen.md) for what they prove.
