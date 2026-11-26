# rev: revision experiments X1–X7 (INT8 gap, stalls, rounding, re-rounding, vLLM 0.24)

Seven jobs, pre-registered together and run one at a time on one H100 by `queue.sh`. X1–X3 split the INT8 accuracy gap of the GSM8K PPO runs into a training effect and a scoring cost by rerunning R1 and R3 with FP32 checkpoints scored in BF16 and in INT8; X5 tests whether R4 and R5 stall early equally often; X4 whether the s = 1.5 rounding between R4 and R5 acts like ulp noise; X6 whether the rollout tests' FP8 ratios at s = 1.5 are BF16 re-rounding noise; X7 whether their INT8 identity holds on vLLM 0.24, the RL runs' version. The paper reports the outcomes in Sections 6.1, 6.2 and 6.4 and Appendices C.2, C.3, C.6 and C.7.

The jobs build on other experiments, named here as in the code: S1, the rollout tests ([h100](../h100/README.md), with the scripts of [e0](../e0/README.md)); S2, the exact training loop ([s2](../s2/README.md)); S3, the GSM8K PPO runs ([s3](../s3/README.md)); E2, the recorded run ([e2](../e2/README.md)).

| | |
|---|---|
| **Paper** | Section 6.1, UAQ leaves quantized rollouts unchanged (X6, X7); Section 6.2, Matched optimizer settings reproduce UAQ exactly (X4); Section 6.4, GSM8K PPO: a reproduction attempt and the UAQ experiment ("Results": X5; "INT8 rollouts cost accuracy in our setup": X3, rows T–D of Table "Registered tests and main contrasts"); Appendix C.2 Rollout invariance, C.3 Exact training loop, C.6 GSM8K PPO ("Stalls and the INT8 gap"), C.7 Scoring split (Tables "The INT8 gap split into a training effect and a scoring cost" and "The runs of Section 6.4 and their reruns with checkpoints"); Appendix F, Pre-registrations ("The scoring split, stall test, rounding test, re-rounding draws and vLLM 0.24 check") |
| **Hardware** | One H100 NVL, 94 GB (Appendix C.1). Table "Compute per experiment": reruns with checkpoints (X3) 4.6–5.4 h per run; stall test (X5) about 23 min per 29-step run, 70 runs; rounding test (X4) about 20 min per arm, seven arms; re-rounding draws (X6) 46 min at 1.5B and 55 min at 7B for the ten draws. The job table below gives every job's run time; the whole queue needs about 72 h |
| **Software** | From `experiments/common/setup.sh`: venv `verl` (VeRL v0.9.1, vLLM 0.24.0, PyTorch 2.11, Transformers 5.9.0) for X1–X3, X5 and X7's scoring; venv `qurl` (vLLM 0.33.0, PyTorch 2.14) for X4, X6 and X7's S1-side steps; venv `llmc` (llm-compressor 0.15.0) for INT8 W8A8 checkpoints in X6 and X7. The `qurl` package (`qurl/src`) is put on `PYTHONPATH` by `common/env.sh`. `x4_analysis.py` needs numpy; the other analyses need only Python's standard library |

## How it works

- **Frozen analyses.** The designs and decision rules were registered together (paper, Appendix F), and the five analyses `x3_analysis.py`–`x7_analysis.py` apply them; they are frozen. Their SHA-256 hashes are in `registration.sha256`; `queue.sh` refuses to start and `preflight.sh` reports MISS if one differs.
- **Queue.** `queue.sh` runs 81 jobs in this order: X1, X7, X2, X3 (R1 s1, R3 s1, R1 s2, …), X5 (per seed: R4, R5, R3), X4, X6. A job is skipped once `results/<job>/done` exists.
- **Scorer** (`score_gsm8k.py`, called through `common.sh`'s `score`). GSM8K's 1,319 test problems as VeRL validates S3's runs: the test parquet's prompts under the chat template, greedy decoding up to 512 tokens, VeRL's GSM8K reward rule, vLLM 0.24. `bf16` serves the weights in BF16 (the R1/R2 rollout engine). `int8` quantizes every decoder linear weight with the rollout's own quantizer (`qurl.quant.quantize_rows`, per row, from the checkpoint's FP32 or BF16 values, on the GPU) into a compressed-tensors INT8 W8A8 checkpoint with S3's config (`qurl/src/qurl/int8_w8a8_config.json`), served by vLLM's CUTLASS INT8 kernel: the model the R3–R6 rollout engine holds after a sync.
- **FP32 merger** (`merge_fp32.py fsdp|e2`). VeRL 0.9.1's merger casts to BF16, which moves weights by up to half an INT8 step. This one keeps FP32 (`--require-fp32` refuses anything else) and checks the key set against the base model.

| Job (`results/` path) | Question | Paper | Script(s) | Analysis | Run time |
|---|---|---|---|---|---|
| X1 `x1_base` | Base model and S3's UAQ checkpoint in both formats: the scorer at step 0, INT8 cost before training, Theorem 1 at the level of accuracy | Appendix C.7 (the gate's step 0); otherwise descriptive | `x1_base.sh` | `x3_analysis.py` | about 10 min |
| X2 `x2_e2dumps` | INT8 scoring cost along E2's INT8-trained run, from its recorded FP32 weights | not in the paper (descriptive) | `x2_e2dumps.sh` | `x3_analysis.py` | about 1 h |
| X3 `x3/rev_x3_<arm>_s<seed>` | Is S3's INT8 gap a cost of INT8 training (T) or of INT8 scoring (C3)? | Section 6.4; Appendix C.7 | `x3_run.sh <arm> <seed>` (R1, R3; seeds 1–3) | `x3_analysis.py` | about 6 h per run (5 h training), 6 runs |
| X4 `x4_rounding` | Does the s = 1.5 rounding between R4 and R5 act like ulp noise? | Section 6.2; Appendix C.3 | `x4_run.sh`, `x4_train.py` | `x4_analysis.py` | about 20 min per arm, 7 arms |
| X5 `x5/rev_x5_<arm>_s<seed>` | Do R4 and R5 stall early equally often? | Section 6.4; Appendix C.6 | `x5_run.sh <arm> <seed>` (R4, R5: seeds 6–35; R3: 6–15) | `x5_analysis.py` | about 25 min per run, 70 runs |
| X6 `x6_fp8null` | Are S1's FP8 ratios at s = 1.5 BF16 re-rounding noise? | Section 6.1; Appendix C.2 | `x6_run.sh` | `x6_analysis.py` | about 2.5 h (2 h without INT8) |
| X7 `x7_s1_vllm024` | Does S1's INT8 identity hold on vLLM 0.24, the RL runs' version? | Section 6.1; Appendix C.2 | `x7_run.sh` | `x7_analysis.py` | about 10 min (15 if checkpoints are rebuilt) |

- **X1.** Scores Qwen2.5-0.5B-Instruct (step 0 of every S3 run) and S3's UAQ checkpoint (s = 1.5, FP32) in BF16 and INT8. The base model's scores are the scorer's step-0 values in X3's gate. By Theorem 1 the UAQ checkpoint's INT8 score equals the base model's, up to the FP32 rounding of W / 1.5 (descriptive).
- **X2.** E2's run records every synced FP32 tensor at 14 syncs (1, 2, 3, 5, 9, 17, 33, 65, 66, 129, 257, 258, 435, 436; sync k holds the weights after step k − 1). X2 takes the first `experiments/e2/results/<tag>/dumps/full/` folder that holds sync 436, merges each sync (`merge_fp32.py e2`) and scores it in both formats. Without such dumps the job writes `SKIPPED`.
- **X3.** S3's own call, `experiments/s3/arm.sh <arm> rev_x3_<arm>_s<k> 435 trainer.test_freq=29 data.seed=<k> actor_rollout_ref.rollout.seed=<42+k>`, plus `trainer.val_before_train=True`, `trainer.save_freq=29` with model-only actor and critic checkpoints (one critic kept) and `trainer.resume_mode=disable`. R1 has BF16 rollouts; R3 is QuRL (INT8 W8A8 rollouts, TIS, ACR). Each actor checkpoint (steps 29, 58, …, 435) is merged in FP32, scored in both formats and deleted, except step 435.
  - *Quantities*, in accuracy points; "late" is the mean over steps 319, 348, 377, 406 and 435. T = BF16(R1) − BF16(R3), the training effect; C3 = BF16(R3) − INT8(R3), the scoring cost on INT8-trained weights; C1 = BF16(R1) − INT8(R1), the scoring cost on BF16-trained weights; D = C3 − C1; G = BF16(R1) − INT8(R3) = T + C3, the gap as S3 measured it (descriptive). Each is paired over seeds 1–3, with t-intervals on n − 1 degrees of freedom.
  - *Gate*, applied first: the scorer in each run's own format (R1: BF16, R3: INT8; at step 0, X1's base-model scores) against VeRL's validation at steps 0–435, where per format the mean signed difference must be within ±0.5 points, the mean absolute difference at most 1.0 and no difference above 3.0. If it fails, every verdict is marked "(scorer not validated)".
  - *Verdicts* for T, C3, C1 and D, with a ±2-point margin: positive if the 95% CI lies above 0 ("within the margin" is added if the 90% CI's upper end is at most +2); negative if it lies below 0; no effect if neither and the 90% CI lies within [−2, +2]; inconclusive otherwise. A contrast needs all three seeds with all five late steps scored in both formats, otherwise it is "incomplete".
- **X4.** `x4_train.py` runs one arm of S2's deterministic loop and imports `experiments/s2/s2_train.py` (**frozen**) unchanged: Qwen2.5-0.5B-Instruct, s = 1.5, lr 1e-6, seed 0, 50 rollout batches of 8 prompts × 4 samples. Arms in run order: R4 (UAQ), R5 (Theorem 2(b)–(c) settings), R5p (R5 with every W<sub>QKV</sub> and γ element moved by ±1 ulp at step 0), R4_repeat (must be bit-identical to R4), R5_seed1 (sampling seed 1, same prompts), R4p (likewise for R4), R5_seed1_full (seed 1 for sampling and data order). The GSM8K training set is copied from S2's outputs (`experiments/s2/results/*/gsm8k_train.jsonl`) if there are any, and downloaded otherwise; a probe set of 16 of its questions is made first.
  - *Rule metrics*: the relative L2 distances P<sub>W</sub>, P<sub>γ</sub>, P<sub>rest</sub> of fixed random subsets of the master weights (mapped to original coordinates), and Q<sub>π32</sub>, the FP32 policy's mean |Δlog π| on the probe tokens; at every step from 5 to T, the last step that R4, R5 and at least one noise pair reached.
  - *Band*: D = (R4, R5) is the question and (R5, R5p), (R4, R4p) are the noise pairs. At each step, with lo and hi the smallest and largest value over the noise pairs, D is ABOVE if M<sub>D</sub> > 2 hi and BELOW if M<sub>D</sub> < lo/2.
  - *Verdict*: ULP-NOISE-LIKE if no step is ABOVE or BELOW on any rule metric; LARGER-THAN-ULP-NOISE (some ABOVE, none BELOW); SMALLER-THAN-ULP-NOISE (some BELOW, none ABOVE); MIXED (both); INVALID, for example if R4_repeat is not bit-identical to R4; INCOMPLETE if R4, R5 or both noise pairs are missing, or T < 5. Secondary, against the seed change S = (R5, R5_seed1): SEED-BOUNDED if M<sub>D</sub> ≤ 2 M<sub>S</sub> at every step, else EXCEEDS-SEED; SATURATED if M<sub>D</sub> ≥ M<sub>S</sub>/2 on every rule metric at T (or at the last step before T that S reached), else NOT-SATURATED.
- **X5.** S3's call for 29 steps (`arm.sh <arm> rev_x5_<arm>_s<k> 29 trainer.test_freq=29` and X3's seed overrides), validated by VeRL at step 29. A run stalls if that validation is below 10%. Primary test: exact McNemar (a two-sided binomial test with p = 1/2 on the discordant seeds), R4 against R5 over the 30 paired seeds: "R5 stalls more often" if p < 0.05 and more seeds where only R5 stalled than where only R4 did, "R4 stalls more often" for the reverse, "no detectable difference" otherwise. R3 is a reference.
- **X6.** For Qwen2.5-Math-1.5B and -7B (S1's tags `math1.5b`, `math7b`): UAQ checkpoints at s = 1.45, 1.46, …, 1.55 without 1.5, built one at a time with S1's `experiments/e0/make_uaq_checkpoints.py` and deleted once scored. Each is scored on S1's 512 responses with S1's `e0_logprobs.py` on vLLM 0.33: BF16, FP8 per-tensor, FP8 per-channel and (optional) INT8 W8A8. The original and S1's s = 1.5 checkpoint are re-scored to check S1's environment.
  - *Ratios*, computed as S1's `analyze_s1.py` does: R(s) = M(μ<sub>s</sub>, π<sub>s</sub>) / M(μ<sub>orig</sub>, π<sub>orig</sub>), each checkpoint's quantized policy against its own BF16 policy, with M the mean |Δlog p| (primary) or k3 KL (secondary; importance-weighted by π<sub>s</sub>/π<sub>orig</sub>). R<sub>obs</sub> is S1's own s = 1.5 ratio, from S1's score files.
  - *Verdict* per model, quantizer and metric, with at least 8 usable draws: consistent with re-rounding noise if R<sub>obs</sub> lies within the draws' range; systematic if it lies outside the range and outside the 95% prediction interval m ± t(0.975, n − 1)·SD·√(1 + 1/n); borderline otherwise. The primary cells are FP8 per-tensor and per-channel at 1.5B and 7B on mean |Δlog p|. If X6's re-scores differ from S1's by more than S1's shuffled-batch noise floor, the cell's verdict uses X6's own s = 1.5 ratio instead; the report marks which.
- **X7.** S1's INT8 W8A8 and BF16 scoring of Qwen2.5-0.5B-Instruct (original, original with shuffled batches, UAQ s = 2 and s = 1.5), repeated on vLLM 0.24 with S1's `e0_logprobs.py`, responses and checkpoints (missing ones are rebuilt with S1's scripts). Readings: identity at s = 2 if INT8 log-probabilities are bit-identical to the original's on every token; at s = 1.5, "no s-fold reduction" if both 95% CIs lie above 2/3 (mean |Δlog p|) and 4/9 (KL); CUTLASS if every INT8 run selected it.

## Run it

After the environment setup ([docs/environments.md](../../docs/environments.md)): venvs `verl` (with S3's critic patch), `qurl` and `llmc`, and the GSM8K parquet files in `$DATA_ROOT/gsm8k` (`experiments/common/setup.sh verl --critic-patch`, `venvs`, `gsm8k`). The jobs also need models, disk and the outputs of other experiments, at the paths below; run those experiments first.

| Needed by | What | Where the jobs look | Made by |
|---|---|---|---|
| X1, X5 (arm R4) | S3's UAQ checkpoint (s = 1.5, FP32) | `$MODELS/qwen0.5b-instruct-uaq1.5` | the command below, or S3's `uaq_queue.sh` |
| X1–X5, X7 | Qwen2.5-0.5B-Instruct | the Hugging Face cache | `setup.sh gsm8k` downloads it; X1–X3 read it from the cache only |
| X6 | Qwen2.5-Math-1.5B and Qwen2.5-Math-7B | the Hugging Face cache | downloaded on first use if missing |
| X2 | the full dumps of a 435-step E2 run | `experiments/e2/results/<tag>/dumps/full/` | `experiments/e2/e2_run.sh` ([e2](../e2/README.md)); without them X2 is skipped |
| X4 | S2's loop, `s2_train.py` (code); GSM8K's training set | `experiments/s2/` (`X4_S2_DIR`); `experiments/s2/results/*/gsm8k_train.jsonl` | ships with [s2](../s2/README.md); the training set is downloaded if S2 has not run |
| X6 | S1's responses; for the analysis, S1's score files (`score_*.json`) | `experiments/h100/results/math1.5b/`, `math7b/` (`S1_RESULTS`) | `experiments/h100/s1_run.sh` ([h100](../h100/README.md)) |
| X7 | S1's responses and score files for the 0.5B model | `experiments/h100/results/qwen0.5b-instruct/` | `experiments/h100/s1_run.sh`; X7 samples the responses again if they are missing |
| X6, X7 | S1's UAQ and INT8 W8A8 checkpoints | `$S1_WORK/<tag>/` | `s1_run.sh`; rebuilt with S1's scripts if missing |
| X5's analysis (optional `--s3`) | S3's runs of R3, R4 and R5, for descriptive pooled stall counts | `experiments/s3/results/uaq_<arm>_s<seed>/` | S3's `uaq_queue.sh` ([s3](../s3/README.md)) |

Keep 100 GB of free disk, as `preflight.sh` asks (X3 peaks at about 35 GB per run, X6 at about 25 GB).

```bash
. experiments/common/env.sh
CUDA_VISIBLE_DEVICES= "$PY_VERL" -m qurl.uaq --model Qwen/Qwen2.5-0.5B-Instruct --s 1.5 \
  --out "$MODELS/qwen0.5b-instruct-uaq1.5"   # S3's UAQ checkpoint, on the CPU, if it is missing
bash experiments/rev/preflight.sh          # read-only: GPU, disk, code, venvs, data, models, earlier results, hashes
nohup bash experiments/rev/queue.sh > experiments/rev/queue.log 2>&1 < /dev/null &   # start or resume every job
bash experiments/rev/queue.sh --list       # plan and status of every job
bash experiments/rev/queue.sh --progress   # X3/X5 training progress (experiments/s3/progress.sh)
bash experiments/rev/x3_run.sh R3 1        # single jobs, as the queue calls them
bash experiments/rev/x5_run.sh R4 6
bash experiments/rev/x6_run.sh             # likewise x1_base.sh, x2_e2dumps.sh, x4_run.sh, x7_run.sh
```

- **Resuming.** Start the queue again: finished jobs are skipped and failed ones retried. A failed job is logged and the queue goes on (`STOP_ON_FAIL=1` stops it). X3 and X5 move an unfinished RL run aside (`<tag>.incomplete.<unix time>`) and start it over; an X3 run that finished training goes straight to merging and scoring. X4 skips finished arms; X6 and X7 skip existing scores. Data rule (pre-registered): every completed run counts, and a crashed run is re-run with the same seed.
- **GPU.** The queue waits until no `pilot.sh` or `main_ppo` process and no GPU compute process is left (polling every `WAIT_POLL` seconds, default 60). X6 and X7 wait up to `X_GPU_WAIT` seconds (default 1200; 0 skips the check).
- **Environment.** Paths come from [common/env.sh](../common/env.sh). X3 and X5 run through S3's `arm.sh` and `pilot.sh`, which export `QURL_REFIT_S3_COMPAT=1` and `QURL_CLIP_NORM=fp32` and use `QURL_S=1.5`, `BASE_LR=1e-6` and `QURL_TIS_C=2.0` unless these are set. Their RL runs are written to `experiments/s3/results/<tag>/`. There is no `DRY_RUN` or `FORCE`.
- **Overrides** (smoke tests; see each script's header): `X4_STEPS`, `X4_ARMS`, `X4_EXTRA`, `X4_RES`, `X4_PY`, `X4_S2_DIR` (default `experiments/s2`); `X6_MODELS`, `X6_DRAWS`, `X6_INT8=0` (no INT8), `X6_MIN_FREE_GB` (default 10), `X6_PRUNE_CACHE=0`; `X7_N`; `VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel` for X7 on a GPU without CUTLASS INT8. The scorer reads the GSM8K test set from `$DATA_ROOT/gsm8k/test.parquet`.

## Files

| File | Role |
|---|---|
| `queue.sh` | Runs every job in order, one at a time; `--list`, `--progress`; checks `registration.sha256` and waits for the GPU |
| `preflight.sh` | Read-only check before the queue: GPU, disk, code, venvs, data, models, S1 and E2 outputs, the frozen hashes and `s2_train.py`'s |
| `common.sh` | Shared settings of X1–X3 and X5 (venv `verl`, base and UAQ model) and the `score` helper |
| `score_gsm8k.py` | GSM8K test scorer, BF16 or INT8 W8A8, on vLLM 0.24 |
| `merge_fp32.py` | FP32 Hugging Face model from a VeRL FSDP actor checkpoint (`fsdp`) or an E2 dump (`e2`) |
| `x1_base.sh` | X1: four scorings |
| `x2_e2dumps.sh` | X2: merge and score E2's recorded syncs |
| `x3_run.sh` | X3, one run: train, merge, score |
| `x3_analysis.py` | **frozen**; X1–X3: gate, T, C3, C1, D; X1 and X2 descriptive |
| `x4_run.sh` | X4: probe set and seven arms, then the analysis |
| `x4_train.py` | X4, one arm of S2's loop |
| `x4_analysis.py` | **frozen**; X4 verdict (needs numpy) |
| `x5_run.sh` | X5, one 29-step run |
| `x5_analysis.py` | **frozen**; X5 stall test |
| `x6_run.sh` | X6: draws and scores, then the analysis |
| `x6_analysis.py` | **frozen**; X6 verdicts |
| `x7_run.sh` | X7: scores on vLLM 0.24, S1's analyses, then X7's |
| `x7_analysis.py` | **frozen**; X7 readings |
| `registration.sha256` | the registered SHA-256 hashes of the five frozen analyses, checked by `queue.sh` and `preflight.sh` |

The frozen analyses are kept byte for byte ([docs/frozen.md](../../docs/frozen.md)): their docstrings and help texts name the directory layout the experiments ran in (`~/qurl/rev/results` for this folder's `results/`) and a document that is not part of this release.

## Outputs

Each job writes `experiments/rev/results/<job>/`, with a `done` file when complete.
- `x1_base/`: `orig_<bf16|int8>.json`, `uaq1.5_<bf16|int8>.json`. Each scorer JSON (accuracy, per-problem scores, response lengths, versions) has a `.log` and a `.kernel` (vLLM's INT8 kernel) next to it.
- `x2_e2dumps/`: `sync<kkkk>_<bf16|int8>.json` and `source.txt`, or `SKIPPED`.
- `x3/rev_x3_<arm>_s<k>/`: `step<t>_<bf16|int8>.json` for t = 29, 58, …, 435, and copies of the run's `metrics.jsonl`, `summary.txt`, `env.txt`, `arm.txt`. The RL run itself is in `experiments/s3/results/rev_x3_<arm>_s<k>/` (S3's layout); its step-435 FP32 weights stay in `experiments/rev/ckpt/<tag>/hf_step435`.
- `x5/rev_x5_<arm>_s<k>/`: copies of `metrics.jsonl`, `summary.txt`, `env.txt`, `arm.txt`; the run is in `experiments/s3/results/rev_x5_<arm>_s<k>/`.
- `x4_rounding/`: per arm `<arm>/` (`meta.json`, `log.jsonl`, `steps/step_NNNN.npz`) and `<arm>.log`; `probe.npz`, `gsm8k_train.jsonl`, `sha256.txt`, `gpu.txt`, `x4_report.txt` (last line: the verdict), `x4_metrics.json`.
- `x6_fp8null/`: per model `<tag>/score_<none|fp8-per-tensor|fp8-per-channel|int8-w8a8>_<orig|s1.5|s1.45|…>.json`, `checkpoints.jsonl`, `responses.sha256`, `kernels.txt`, `run.log`, `build.log`; `manifest.txt`, `progress.log`, `x6_analysis.txt`.
- `x7_s1_vllm024/`: `score_<none|int8-w8a8>_<orig|orig_shuffled|s2|s1.5>.json`, `manifest.txt`, `int8_codes.txt`, `kernels.txt`, `run.log`, `summary.txt` (S1's `analyze_e0.py`), `s1_analysis.txt` (S1's `analyze_s1.py`), `x7_analysis.txt`, and `responses.json` if S1's were missing.
- Scratch checkpoints in `experiments/rev/tmp/` are deleted after use.

## Analysis

X4, X6 and X7 run their frozen analysis at the end of the job and write its report into their folder. X3 and X5 are analysed once all their runs are done. To compute every report from your outputs (any Python 3; numpy for X4):

```bash
R=experiments/rev/results
python -I experiments/rev/x3_analysis.py --results $R --out $R/x3_analysis.txt
python -I experiments/rev/x5_analysis.py --results $R --s3 experiments/s3/results --out $R/x5_analysis.txt
python -I experiments/rev/x4_analysis.py $R/x4_rounding     # writes x4_report.txt and x4_metrics.json there
python -I experiments/rev/x6_analysis.py --results $R --s1 experiments/h100/results     # writes x6_fp8null/x6_analysis.txt
python -I experiments/rev/x7_analysis.py --results $R --s1 experiments/h100/results/qwen0.5b-instruct   # x7_s1_vllm024/x7_analysis.txt
python -I experiments/rev/x3_analysis.py --self-test        # every analysis has --self-test
```

`--out` (x4: `--report` and `--json`) sends a report elsewhere. What the paper takes from each report:

- **`x3_analysis.txt`** (X1–X3): the gate; "Late accuracy per seed" (the per-seed values of Table "The INT8 gap split into a training effect and a scoring cost", Appendix C.7); "Registered contrasts", T, C3, C1 and D with their intervals and verdicts, and G with the share C3/G (that table, and rows T–D of Table "Registered tests and main contrasts", Section 6.4). The step-435 contrasts, the time course and the X1 and X2 sections are descriptive.
- **Table "The runs of Section 6.4 and their reruns with checkpoints"** (Appendix C.7) compares VeRL's own validations (`val-core/openai/gsm8k/acc/mean@1`: step 29 and late accuracy) of X3's reruns (`x3/rev_x3_<arm>_s<k>/metrics.jsonl`) with S3's runs of the same arm and seed (`experiments/s3/results/uaq_<arm>_s<k>/`); no script in this folder prints it.
- **`x5_analysis.txt`**: each run's step-29 validation and stall flag, each arm's stall rate, the McNemar test and its verdict (Section 6.4, "Results"; Appendix C.6, "Stalls and the INT8 gap").
- **`x4_rounding/x4_report.txt`**: the comparison of D with the noise band and with the seed change per metric and step; its last line is the verdict (Section 6.2; Appendix C.3). It needs the per-step arrays in `x4_rounding/<arm>/steps/`.
- **`x6_fp8null/x6_analysis.txt`**: the verdict per model, quantizer and metric, with the primary cells and the null's location (Section 6.1; Appendix C.2).
- **`x7_s1_vllm024/x7_analysis.txt`**: the identity at s = 2, the s = 1.5 ratios with their CIs and the kernel, next to S1's run on vLLM 0.33 (Section 6.1; Appendix C.2).
- **Tests.** `python -m pytest experiments/tests/test_frozen.py` checks the five analyses against `experiments/frozen.sha256` and their pins in `registration.sha256`, `preflight.sh`'s pin of `s2_train.py`, and runs every `--self-test` (x4's and x6's need numpy). `bash experiments/tests/shell/trace.sh x1_run x2_run x3_run x4_run x5_run x6_run x7_run rev_preflight q_rev_list` runs the job scripts, `preflight.sh` and `queue.sh --list` and their as-run versions in [`as_run/`](../../as_run/) with a stand-in Python, and compares the commands they issue up to the reviewed differences in `experiments/tests/shell/expected/`.
