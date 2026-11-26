# h100 (S1): rollout invariance on vLLM's quantized kernels

Does UAQ change the rollout policy that vLLM's quantized kernels serve? S1 samples 512 GSM8K responses per model from the BF16 original and teacher-forces every response token under the original and UAQ checkpoints (s = 2 and 1.5), in BF16, two vLLM FP8 modes and INT8 W8A8. It tests Theorem 1 (Invariance) of Section 3, "UAQ is invisible to absmax quantizers"; the results are in Section 6.1, "UAQ leaves quantized rollouts unchanged", and Appendix C.2.

| | |
|---|---|
| **Paper** | Section 6.1; Appendix C.2, "Rollout invariance", Table "UAQ on vLLM's quantized kernels" (its † comes from `repeat_fp8.sh`; the paragraph "Additional results" also uses X6 and X7, in [rev/](../rev/README.md)). |
| **Hardware** | One H100 NVL (94 GB); 14–18 min per model (Appendix C.1, Table "Compute per experiment"). |
| **Software** | venv `qurl`: Python 3.12, vLLM 0.33.0, torch 2.14.0+cu132. venv `llmc`: llm-compressor 0.15.0, only to write the INT8 checkpoints. Both from `bash experiments/common/setup.sh venvs`, which pins vLLM and llm-compressor to these versions. |

## How it works

`s1_run.sh` runs S1 for one model with the scripts in [e0/](../e0/README.md), where their options are described. Models and tags: `Qwen/Qwen2.5-0.5B-Instruct` (`qwen0.5b-instruct`), `Qwen/Qwen2.5-Math-1.5B` (`math1.5b`), `Qwen/Qwen2.5-Math-7B` (`math7b`).

1. **UAQ checkpoints** (`e0/make_uaq_checkpoints.py`): `uaq_s2` and `uaq_s1.5`, copies of the original with W_Q, W_K, W_V divided by s and every attention input-norm gain multiplied by s, computed in FP32 and stored in BF16. At s = 2 the rescaling is exact; at s = 1.5 BF16 storage re-rounds some weights, and the script counts the Q/K/V codes this changes.
2. **Responses** (`e0/e0_logprobs.py generate`): the first 512 questions of GSM8K's test file, each followed by "Please reason step by step." under the model's chat template; one response each from the original in BF16 (temperature 1, at most 512 tokens, seed 0).
3. **INT8 W8A8 checkpoints** (`e0/make_int8_w8a8.py`, venv `llmc`): llm-compressor's `W8A8` scheme applied to the original, `uaq_s2` and `uaq_s1.5`: static per-channel absmax weight scales, dynamic per-token activation scales, no calibration data, `lm_head` in BF16. `e0/compare_int8_codes.py` compares their stored Q/K/V codes and scales.
4. **Scores** (`e0/e0_logprobs.py score`): the log-probability of every response token, teacher-forced, for each rollout quantizer (BF16, vLLM's online `fp8_per_tensor` and `fp8_per_channel`, INT8 W8A8) and checkpoint (`orig`, `s2`, `s1.5`), and for `orig` with the sequences submitted in a shuffled order (the batch-invariance noise floor). On the H100 NVL, vLLM 0.33.0 serves FP8 with `CutlassFP8ScaledMMLinearKernel` and INT8 with `CutlassInt8ScaledMMLinearKernel`.
5. **Identity summary** (`e0/analyze_e0.py` → `summary.txt`): per quantizer, `orig` against its shuffled run, its repeats, `s2` and `s1.5` (mean, p99 and max |Δlog p|, share of identical tokens), and each configuration's mismatch to the BF16 original.
6. **FP8 repeats** (`repeat_fp8.sh`, run at 0.5B and 1.5B for the paper): `orig` and `s2` re-scored under both FP8 modes in the same batch order. If the repeats equal the first runs, vLLM's FP8 path is run-to-run deterministic and an s = 2 difference is systematic; if not, run-to-run variation explains it. The table's † gives the outcome at 1.5B.
7. **Ratios** (`analyze_s1.py`, frozen → `s1_analysis.txt`): each quantized checkpoint's mismatch to the BF16 policy of the same checkpoint (`none_orig` or `none_s1.5`): mean |log μ − log π| (primary) and the k1 and k3 estimates of KL(π‖μ), importance-weighted by π_s1.5 / π_orig for the UAQ checkpoint. Ratios s1.5 / orig get 95% percentile intervals from a paired bootstrap over responses (2,000 resamples, seed 0). An estimator check, the mean of r − 1 (0 in expectation), flags biased KL estimates; rare tokens with μ ≫ π trip it, so the KL ratios are secondary.

Theorem 1 predicts identical log-probabilities at s = 2 (where the serving path is run-to-run deterministic) and ratios near 1 at s = 1.5, up to the BF16 re-rounding; an s-fold error reduction would give 1/s = 0.667 (mean |Δlog p|) and 1/s² = 0.444 (KL). S1 has no pre-registered decision rule; X6 and X7 were pre-registered (Appendix F).

## Run it

After the environment setup ([docs/environments.md](../../docs/environments.md); S1 needs the venvs `qurl` and `llmc`), from the repository root:

```bash
bash experiments/h100/s1_run.sh Qwen/Qwen2.5-0.5B-Instruct qwen0.5b-instruct
bash experiments/h100/s1_run.sh Qwen/Qwen2.5-Math-1.5B math1.5b
bash experiments/h100/s1_run.sh Qwen/Qwen2.5-Math-7B math7b
bash experiments/h100/repeat_fp8.sh Qwen/Qwen2.5-0.5B-Instruct qwen0.5b-instruct
bash experiments/h100/repeat_fp8.sh Qwen/Qwen2.5-Math-1.5B math1.5b
for t in qwen0.5b-instruct math1.5b math7b; do
  python experiments/h100/analyze_s1.py experiments/h100/results/$t > experiments/h100/results/$t/s1_analysis.txt
done
```

- **Tags.** A tag names the run's results folder, `experiments/h100/results/<tag>/`, and its checkpoint folder, `$S1_WORK/<tag>/`. The commands use the paper's tags, under which the release ships the paper's responses, because the Q/K/V-only test ([qkv/](../qkv/README.md)) and X6 and X7 ([rev/](../rev/README.md)) look S1's outputs up by them; any other tag works for S1 itself and samples new responses.
- **Arguments.** `s1_run.sh <hf id> <tag> [online quant methods]`: the methods are vLLM `quantization` names, `fp8_per_tensor fp8_per_channel` by default; BF16 and INT8 W8A8 always run. `repeat_fp8.sh <hf id> <tag>` needs the responses and checkpoints of `s1_run.sh`. `analyze_s1.py <results dir> [--boot 2000]` needs only numpy.
- **Resuming.** A score whose JSON exists is skipped, and so are the responses, the UAQ checkpoints (if `$S1_WORK/<tag>/uaq_s1.5` exists) and the INT8 checkpoints (if `int8_w8a8_s1.5` exists): re-running a command continues an interrupted run. There is no `DRY_RUN` or `FORCE`; delete an output to redo it.
- **Responses.** The release includes the paper's three response files, `results/<tag>/responses.json` for `qwen0.5b-instruct`, `math1.5b` and `math7b` (token IDs only), and `s1_run.sh` scores them. It samples new responses, after downloading GSM8K's test file from GitHub, only when `results/<tag>/responses.json` does not exist. The files are frozen: their SHA-256 hashes are in `experiments/frozen.sha256`, and the Q/K/V-only test accepts S1's responses only if they match ([qkv/README.md](../qkv/README.md#run-it)).
- **Failures.** A failing FP8 mode is logged (`QUANT <mode> FAILED`), its score files are deleted and the run goes on; a BF16 or INT8 failure stops the script.
- **Paths** ([common/env.sh](../common/env.sh)): `S1_WORK` holds the five checkpoints per model in `$S1_WORK/<tag>` (default `~/e0_work/<tag>`); `VENVS`, `PY_QURL` and `PY_LLMC` select the interpreters; models download into the Hugging Face cache (`HF_HOME`) on first use. Both scripts export `VLLM_USE_FLASHINFER_SAMPLER=0`, so FlashInfer's sampler, which needs nvcc, is not used.
- **GPU.** Each scorer takes 60% of the GPU's memory: run one S1 job per GPU. `kernels.txt` lists the kernels vLLM selected. On a GPU without vLLM's CUTLASS INT8 kernel (SM120, for example), INT8 needs `VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel` and runs on another kernel, so its numbers can differ from the paper's.

## Files

| File | What it is |
|---|---|
| `s1_run.sh` | S1 for one model: steps 1–5 above |
| `repeat_fp8.sh` | the FP8 same-order repeats of `orig` and `s2` (step 6); refreshes `summary.txt` |
| `analyze_s1.py` | **frozen**. The ratios UAQ / original with paired-bootstrap intervals (step 7); report on stdout |

The frozen file's hash is in `experiments/frozen.sha256` ([docs/frozen.md](../../docs/frozen.md)). The two drivers as they ran are in `as_run/experiments/h100/` ([as_run/](../../as_run/README.md)).

## Outputs

In `experiments/h100/results/<tag>/`:

- `responses.json`: `prompt_ids` and `response_ids` per question.
- `score_<quant>_<variant>.json`: the log-probability of every response token, in the order of `responses.json`, and the quantization vLLM reports (about 80 MB per model in all). `<quant>` is `none`, `fp8-per-tensor`, `fp8-per-channel` or `int8-w8a8`; `<variant>` is `orig`, `orig_shuffled`, `s2` or `s1.5`, and for FP8 also `orig_repeat` and `s2_repeat`.
- `checkpoints.jsonl`: per s, the number of Q/K/V weights and the shares of their per-channel INT8 and per-tensor FP8 absmax codes that BF16 re-rounding changes (a reference quantizer in FP32, not llm-compressor's).
- `int8_codes.txt`: the Q/K/V codes and scales stored in the llm-compressor checkpoints, against the original's: share of codes changed, largest relative error of the scale against scale / s, whether the other layers are identical.
- `summary.txt`, `s1_analysis.txt`: the reports of steps 5 and 7.
- `kernels.txt`, `repeat_fp8_kernels.txt`: the kernels vLLM selected in the runs and in the repeats (the latter with torch.compile's cache hits and misses).
- `run.log`, `repeat_fp8.log`, `int8_quantize.log`: the full vLLM and llm-compressor logs; `run.log` also names each model's Hugging Face snapshot.

The checkpoints go to `$S1_WORK/<tag>/` (`uaq_s2`, `uaq_s1.5`, `int8_w8a8_orig`, `int8_w8a8_s2`, `int8_w8a8_s1.5`); X6, X7 and the Q/K/V-only test reuse them when present.

## Analysis

`s1_run.sh` and `repeat_fp8.sh` write `summary.txt`, and the loop in "Run it" writes `s1_analysis.txt`. Both analyses need only numpy and can be re-run on a results folder:

```bash
python experiments/h100/analyze_s1.py experiments/h100/results/<tag>    # prints s1_analysis.txt
python experiments/e0/analyze_e0.py experiments/h100/results/<tag>      # prints summary.txt
```

Where Appendix C.2's numbers come from (`<q>` is `none`, `fp8-per-tensor`, `fp8-per-channel` or `int8-w8a8`):

| Paper | File and row |
|---|---|
| Table, identity: shuffled re-run (mean \|Δlog p\|; identical tokens) | `summary.txt`, `<q>_orig vs <q>_orig_shuffled` (the mean and identical columns) |
| Table, identity: UAQ s = 2 vs. original | `summary.txt`, `<q>_orig vs <q>_s2` |
| Table, † (FP8 at 1.5B) | `summary.txt` of `math1.5b` after `repeat_fp8.sh`, the `_repeat` rows; a token-by-token match needs the score files |
| Table, s = 1.5 ratios and 95% CIs | `s1_analysis.txt`, rows `mad` and `k3`, columns `ratio` and `95% CI (seq boot)` |
| "Checkpoints": the shares of Q/K/V INT8 and FP8 per-tensor codes re-rounded at s = 1.5 | `checkpoints.jsonl`, `int8_per_channel_codes_changed_frac` and `fp8_per_tensor_codes_changed_frac` for s = 1.5 |
| "Checkpoints": the Q/K/V codes that differ in llm-compressor's INT8 checkpoints, and the scale deviation | `int8_codes.txt`, the `s1.5` line |
| s = 2: no code changes, INT8 scales exactly halved | `int8_codes.txt` (the `s2` line), `checkpoints.jsonl` |
| "Serving and tokens": the token counts | `s1_analysis.txt`, first line |
| "Additional results": the share of tokens that shuffled batching changes; the share of the KL carried by the top 1% of tokens | `summary.txt`, the `orig_shuffled` rows; `s1_analysis.txt`, `top 1% of tokens` |

The two code counts differ by design: `checkpoints.jsonl` counts with a reference absmax quantizer in FP32, `int8_codes.txt` counts the codes llm-compressor stored, which vLLM serves; Appendix C.2 reports both. The paragraph "Additional results" also reports X6 (re-rounding draws) and X7 (vLLM 0.24), whose analyses are described in [rev/README.md](../rev/README.md).

The tests that cover this folder (their requirements are in [docs/environments.md](../../docs/environments.md)):

```bash
python -m pytest experiments/tests/test_frozen.py
bash experiments/tests/shell/trace.sh s1_run s1_repeat_fp8
python -m pytest qurl/tests/test_as_run_uaq.py
```

- `test_frozen.py`: `analyze_s1.py` and the three `responses.json` match `experiments/frozen.sha256`, and `qkv_analysis.py` and `qkv_run.sh` pin the same hashes.
- `trace.sh`: `s1_run.sh` and `repeat_fp8.sh`, run with a stand-in Python, make the same calls as their as-run versions (the expected difference is empty).
- `test_as_run_uaq.py`: the UAQ checkpoints are byte-identical to the as-run script's ([e0/](../e0/README.md)).
