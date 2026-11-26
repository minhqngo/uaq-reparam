# qkv: S1's rollout test with INT8 on Q/K/V only

S1 ([h100/](../h100/README.md)) teacher-forces 512 GSM8K responses per model with INT8 W8A8 rollouts of the whole model. UAQ rescales only W_Q, W_K and W_V, about 7% of the linear weights, so a whole-model ratio is a weak test of QuRL's account. This test quantizes only the layers that UAQ rescales and asks which of two predictions holds at s = 1.5:

- **QuRL's account** ("the scaling factor s reduces quantization error by a factor of s"): the Q/K/V-only mismatch falls about s-fold. The ratio UAQ / original is then near 1/s = 0.667 for mean |Δlog p| and 1/s² = 0.444 for KL.
- **Theorem 1** (scales recomputed from the rescaled tensors): the quantized policy is unchanged. The ratio is 1, up to the BF16 re-rounding of W/1.5 and 1.5γ in the stored checkpoint, and the log-probabilities are bit-identical at s = 2.

The test is pre-registered: its decision rules are below, and its analysis, `qkv_analysis.py`, is frozen. A pre-registered addendum repeats the s = 2 check with vLLM's torch.compile and CUDA graphs off.

| | |
|---|---|
| **Paper** | Section 6.1, "INT8 rollouts match exactly at s = 2"; Appendix C.2, "Registered test of Q/K/V alone" and Table 7 ("Registered UAQ test with INT8 W8A8 on Q/K/V alone"); the addendum is the follow-up in its "Exactness at s = 2" item; registration in Appendix F ("Q/K/V-only test"). |
| **Hardware** | One H100 NVL (94 GB). Per model, 6–9 min for stage A and 20–29 min for its ten draws; 8 min for the addendum (Appendix C.1, Table "Compute per experiment"). |
| **Software** | S1's environments: venv `qurl` (Python 3.12, vLLM 0.33.0, torch 2.14.0+cu132) for scoring, UAQ checkpoints, the checks and the analyses; venv `llmc` (llm-compressor 0.15.0) for the INT8 checkpoints; both from `bash experiments/common/setup.sh venvs`. `qkv_analysis.py` needs numpy, `eager_analysis.py` only the standard library. |

## How it works

Everything is S1's ([h100/](../h100/README.md)) except which layers are quantized.

### Design

- **Models and tokens.** Qwen2.5-0.5B-Instruct, Qwen2.5-Math-1.5B and Qwen2.5-Math-7B (S1's tags `qwen0.5b-instruct`, `math1.5b`, `math7b`), with S1's 512 responses per model, whose SHA-256 is checked. Every response token is teacher-forced with S1's `e0_logprobs.py` on vLLM 0.33 ([e0/](../e0/README.md)).
- **Checkpoints.** The original, and S1's UAQ checkpoints at s = 2 and s = 1.5 (`e0/make_uaq_checkpoints.py`).
- **Rollout quantizer `int8-qkv`** (`make_int8_qkv.py`, venv `llmc`). S1's INT8 W8A8 (llm-compressor's `W8A8` scheme: static symmetric per-channel absmax weight scales, dynamic symmetric per-token activation scales, round to nearest, no calibration data), applied to `self_attn.q_proj`, `k_proj` and `v_proj` only; every other linear layer, `lm_head` included, stays in BF16. The script checks the layers it quantized, the saved scheme and the saved INT8 tensors, and stops on any mismatch.
- **Checks before scoring** (`check_int8_qkv.py`, no GPU). `layers`: vLLM's own compressed-tensors code must give the INT8 scheme to every fused `qkv_proj` and to no other layer; the run stops for a model that fails. `codes`: the stored Q/K/V codes and scales and the norm gains of the UAQ checkpoints against the original's, exactly. `same`: whether the Q/K/V codes and scales are bit-identical to those of S1's whole-model INT8 checkpoint.
- **Stage A, per model.**
  - BF16 policies: `none_orig`, `none_s2`, `none_s1.5`.
  - Q/K/V-only INT8: `int8-qkv_orig`, `int8-qkv_s2` and `int8-qkv_s1.5`. Also `int8-qkv_orig_repeat`, a same-order repeat that shows run-to-run variation, and `int8-qkv_orig_shuffled`, S1's shuffled-batch noise floor.
  - S1's whole-model INT8 checkpoint, re-scored: `int8-w8a8_orig`.
- **Stage B, per model (secondary): re-rounding draws.** As in X6 ([rev/](../rev/README.md)), UAQ checkpoints are built at s = 1.45, 1.46, …, 1.55, without 1.5, and each is scored in BF16 and with `int8-qkv`. In exact arithmetic each is the original model, so the draws show how far BF16 re-rounding alone moves the ratio.

### Metrics

S1's, computed with its `analyze_s1.py`, imported unchanged. For each response token, d = log μ − log π, where π is the BF16 policy of the same checkpoint.

- **Primary:** mean |d| (mad).
- **Secondary:** mean k3 = e^d − 1 − d, the estimate of KL(π‖μ). For UAQ checkpoints it is weighted by π_s/π_orig per token, because the tokens were sampled from π_orig.
- **Ratio** R = M(UAQ) / M(original). The 95% CI is S1's paired percentile bootstrap over the 512 responses: 2000 resamples, `numpy.random.default_rng(0)`.

### Decision rules

**Primary, per model: R_mad at s = 1.5.**

| Verdict | 95% CI of R_mad | Share of the s-fold reduction, f = (1 − R)/(1 − 1/s) |
|---|---|---|
| no reduction (Theorem 1) | within [0.90, 1.10] | \|f\| ≤ 0.3 |
| s-fold-like reduction (QuRL's account) | entirely below (1 + 1/s)/2 = 5/6 ≈ 0.833 | f > 0.5 |
| increase | entirely above 1.10 | |
| partial | otherwise | |

**Overall.** Theorem 1 is supported over QuRL's account if all three models give "no reduction", and QuRL's account is supported if all three give "s-fold-like reduction"; any other combination is reported model by model.

**Secondary, per model.**

- **R_k3 at s = 1.5.** The same rule, with the band [0.80, 1.25] and the threshold (1 + 1/s²)/2 = 13/18 ≈ 0.722.
- **Exactness at s = 2.** The stored checkpoint must show no changed Q/K/V code, scales exactly halved, norm gains exactly 2γ and every other tensor identical. The log-probabilities of `int8-qkv_s2` are then **exact** if they are bit-identical on every token to `int8-qkv_orig` or to its same-order repeat; **not exact** if they differ from both while those two are bit-identical; **masked by run-to-run variation** if they differ from both while those two also differ from each other.
- **Draws** (at least 8 usable). X6's registered rule (`x6_analysis.judge`, imported unchanged) applies to both metrics. R at s = 1.5 is **consistent with re-rounding noise** if it lies inside the draws' range, **systematic** if it lies outside both the range and the 95% prediction interval, and **borderline** otherwise. The draws' mean R, with its 95% t-interval, is UAQ's effect near s = 1.5 averaged over re-rounding; it is read with the primary bands.

**Descriptive.**

- **Share.** φ = M(`int8-qkv_orig`) / M(`int8-w8a8_orig`), both against `none_orig`, with bootstrap CIs: the share of S1's whole-model mismatch that Q/K/V-only quantization carries.
- **QuRL's whole-model reference.** Per token, e' = e_whole − (1 − 1/s)·e_qkv, an s-fold cut of the Q/K/V part if the two errors add per token. M(e') / M(e_whole) is reported next to S1's measured ratios.
- **Reproduction of S1.** This run's `none_orig` and `int8-w8a8_orig` against S1's files, relative to S1's shuffled floors.
- **Other.** k1, the estimator check mean(r − 1), the per-token error correlation, the shuffled-batch floor and the kernels used.

**Validity.** A score file counts only if it is finite and aligned token for token with S1's responses. A model's verdicts are "invalid" if the layer check failed for a checkpoint they use, if S1's responses do not have the registered SHA-256, or if `int8-qkv_orig` lies within 1e-3 of `none_orig` in mean |d| (S1's guard for a configuration that quantized nothing). A model is "incomplete" if a stage-A file is missing or unusable. A draw that is missing, fails its layer check or quantized nothing is dropped.

### Predictions

- **Theorem 1:** "no reduction" at all three sizes, for both metrics; "exact" at s = 2 at 1.5B and 7B, and at 0.5B either "exact" or "masked"; s = 1.5 ratios consistent with re-rounding noise.
- **QuRL's account:** "s-fold-like reduction".
- **φ:** no prediction.

### Addendum: the s = 2 check in eager mode

The addendum tests whether vLLM's torch.compile, which compiles and caches an engine for each checkpoint separately, explains the main run's s = 2 result at 0.5B (Appendix C.2), by scoring without compilation. Its analysis, `eager_analysis.py`, is frozen as well.

- **Inputs.** The same responses, checkpoints and scorer as the main run.
- **Eager mode.** torch.compile and CUDA graphs are off (vLLM's `enforce_eager=True`). `eager_score.py` imports S1's `e0_logprobs.py` unchanged and adds only that argument to the engine it builds.
- **Runs.** Per model (0.5B, 1.5B, 7B) and format (BF16, `none`; Q/K/V-only INT8, `int8-qkv`), three scorings in this order: the original, s = 2, and a same-order repeat of the original; 18 scorings in all.
- **Validity.** A scoring counts only if its log shows `enforce_eager=True` in the engine configuration and no torch.compile or CUDA-graph capture (`eager_check.txt`). A cell with a non-eager scoring is "invalid"; one with a missing or unusable scoring is "incomplete".
- **Verdict per model and format**, as for the main run: exact, not exact, or masked by run-to-run variation.
- **The compiled-variant reading** of the 0.5B result is supported if both formats at 0.5B are "exact", contradicted if either is "not exact", and inconclusive otherwise. Secondary: "s = 2 bit-identical in eager mode at all three sizes in both formats" holds if all six cells are "exact". Descriptive: the eager scores of the original against the main run's compiled ones, per model and format.
- **Prediction.** "Exact" in both formats at all three sizes, with each repeat bit-identical to its original.

## Run it

The test scores S1's responses: first run S1 for the three models under the paper's tags ([h100/README.md](../h100/README.md#run-it)), after the environment setup ([docs/environments.md](../../docs/environments.md)). Then, from the repository root:

```bash
. experiments/common/env.sh          # QURL_EXP; VENVS and S1_WORK as S1 used them
export E0_DIR=$QURL_EXP/e0 H100_DIR=$QURL_EXP/h100 REV_DIR=$QURL_EXP/rev
bash experiments/qkv/qkv_run.sh              # run or resume: stage A for each model, then the draws
bash experiments/qkv/qkv_run.sh --list       # what is done
```

- **Paths.** `qkv_run.sh` does not read `common/env.sh`. It takes its paths from the environment, and its defaults for the code of `e0`, `h100` and `rev` (`~/qurl/e0`, `~/qurl/h100`, `~/qurl/rev`) are not this checkout's layout, hence the exports. It reads S1's responses from `$S1_RESULTS/<tag>/responses.json` (default `$H100_DIR/results`), reuses S1's checkpoints in `$S1_WORK/<tag>` (default `~/e0_work`) where they are complete and rebuilds missing ones with S1's scripts, takes its interpreters from `$VENVS` (default `~/venvs`), and writes to `experiments/qkv/results/` (`QKV_RESULTS`) and `$QKV_WORK` (default `~/qkv_work`). Progress goes to stderr and `experiments/qkv/results/progress.log`.
- **Response hashes.** `qkv_run.sh` and `eager_run.sh` accept S1's `responses.json` only if its SHA-256 is that of the paper's responses for the tag (the `RESP_SHA` table in each script; the hashes of `experiments/frozen.sha256`). The release includes those files under the paper's tags and S1 scores them, so the check passes. Responses sampled again pass only if they are byte-identical to the paper's; otherwise the script logs `<tag>: responses SHA-256 <hash> is not S1's: skipping this model`, scores nothing for that model and exits with status 1 ("QKV not complete", "eager addendum not complete").
- **New responses.** There is no override. To run the test on other responses, replace the three hashes in the `RESP_SHA` table of both scripts with those of your files (`sha256sum experiments/h100/results/<tag>/responses.json`). `qkv_analysis.py` checks the registered hashes itself and then reports every model as "invalid" (see Analysis), and `test_frozen.py` fails while `qkv_run.sh` does not pin the paper's hashes.
- **Order and time.** Stage A runs for 0.5B, 1.5B and 7B, then the draws for each, about 2 hours in all (stage A about 25 minutes). `QKV_DRAWS=0` runs stage A only. `QKV_MODELS` and `QKV_DRAW_LIST` are for smoke tests: with them, the analysis states that it is not the registered one and gives no overall verdict.
- **GPU.** Nothing else may run on the GPU meanwhile. The script waits up to 20 minutes for a busy GPU (`QKV_GPU_WAIT`, in seconds), then stops.
- **Resuming.** Finished score files are skipped, so a new start of the same command continues an interrupted run; a failed scoring is retried once. A failed model is reported at the end and retried on the next start.
- **Disk.** Checkpoints go to `$QKV_WORK`, about 60 GB at the end; each draw is deleted once scored. Delete the folder once both runs are done: `eager_run.sh` reuses the Q/K/V-only checkpoints, and rebuilds them if they are gone.
- **Analyses.** The script refuses to start if `qkv_analysis.py` does not match `registration.sha256`. At the end it runs S1's `analyze_e0.py` and `analyze_s1.py` for each model, and `qkv_analysis.py` on all of them (`results/qkv_analysis.txt`).

The addendum, after the main run:

```bash
. experiments/common/env.sh
export E0_DIR=$QURL_EXP/e0 H100_DIR=$QURL_EXP/h100
bash experiments/qkv/eager_run.sh            # run or resume, then eager_analysis.py
bash experiments/qkv/eager_run.sh --list     # what is done
```

It checks S1's responses as `qkv_run.sh` does, reuses the main run's Q/K/V-only checkpoints in `$QKV_WORK/<tag>` and S1's UAQ checkpoints (missing ones are rebuilt as in `qkv_run.sh`), resumes like `qkv_run.sh`, and refuses to start if `eager_analysis.py` does not match `registration_eager.sha256`.

## Files

| File | What it is |
|---|---|
| `qkv_run.sh` | the main run: stage A, the draws, S1's analyses, `qkv_analysis.py` |
| `make_int8_qkv.py` | the Q/K/V-only INT8 W8A8 checkpoints (venv `llmc`) |
| `check_int8_qkv.py` | `layers`: vLLM's layer assignment; `codes`: the stored codes against the original's; `same`: identity with S1's Q/K/V codes |
| `qkv_analysis.py` | **frozen**. The registered analysis; `--self-test` runs it on synthetic data with known answers |
| `registration.sha256` | the SHA-256 of `qkv_analysis.py`, checked by `qkv_run.sh` |
| `eager_run.sh` | the addendum's run, ending with `eager_analysis.py` |
| `eager_score.py` | S1's scorer, unchanged, with `enforce_eager=True` |
| `eager_analysis.py` | **frozen**. The addendum's registered analysis; `--self-test` as above |
| `registration_eager.sha256` | the SHA-256 of `eager_analysis.py`, checked by `eager_run.sh` |

`qkv_analysis.py` imports S1's `h100/analyze_s1.py` and X6's `rev/x6_analysis.py`, both frozen, only if their SHA-256 matches. The frozen files' hashes are in `experiments/frozen.sha256` ([docs/frozen.md](../../docs/frozen.md)).

## Outputs

In `experiments/qkv/results/` (`QKV_RESULTS`):

- `<tag>/`: stage A's score files in S1's layout (`score_<quant>_<variant>.json`, the nine configurations above); `responses.sha256`, the hash of the responses scored; `int8_qkv_build.jsonl` (`make_int8_qkv.py`'s summary per checkpoint), `int8_qkv_check.txt` (the layer check's PASS or FAIL lines), `int8_qkv_codes.txt` (`check_int8_qkv.py codes`), `int8_qkv_same.txt` (`check_int8_qkv.py same`), `int8_codes.txt` (S1's `compare_int8_codes.py` on the Q/K/V-only checkpoints), `kernels.txt` (vLLM's version and linear kernels per scoring); `summary.txt` and `s1_analysis.txt` (S1's analyses); `run.log`; `A.done`; and `checkpoints.jsonl` if a UAQ checkpoint had to be rebuilt.
- `<tag>/draws/`: `score_none_s<s>.json` and `score_int8-qkv_s<s>.json` per draw, `checkpoints.jsonl`, `int8_qkv_build.jsonl`, `int8_qkv_check.txt`, `kernels.txt`, `run.log`, `B.done`.
- `manifest.txt` (GPU, software versions, settings, md5 sums of the scripts, where each checkpoint came from), `progress.log`, `qkv_analysis.txt` (the report), `qkv_summary.json` (its key numbers), `done`.
- `eager/`: per model `<tag>/score_<none|int8-qkv>_<orig|s2|orig_repeat>.json`, `eager_check.txt`, `int8_qkv_check.txt`, `responses.sha256`, `run.log` and `done`; and `manifest.txt`, `progress.log`, `eager_analysis.txt`, `done`.

The checkpoints are in `$QKV_WORK/<tag>/`: `int8_qkv_orig`, `int8_qkv_s2`, `int8_qkv_s1.5`, any UAQ or whole-model INT8 checkpoint rebuilt because S1's was missing, `links/` (the names `compare_int8_codes.py` expects), and each draw's checkpoints while it is scored.

## Analysis

`qkv_run.sh` and `eager_run.sh` end with their analyses. To run them again on your outputs:

```bash
. experiments/common/env.sh
"$PY_QURL" -I experiments/qkv/qkv_analysis.py --results experiments/qkv/results
python -I experiments/qkv/eager_analysis.py --results experiments/qkv/results
```

`qkv_analysis.py` reads S1's results from `experiments/h100/results` (`--s1` to change), prints its report and writes it to `<results>/qkv_analysis.txt`, with the key numbers in `<results>/qkv_summary.json`; `eager_analysis.py` writes `<results>/eager/eager_analysis.txt`. `qkv_analysis.py` checks S1's responses against the registered hashes: a model whose responses are not the paper's is reported as "invalid", with its ratios and verdicts still printed, and the overall verdict is then "incomplete: not every model has a primary verdict".

Where the paper's numbers come from (in `qkv_analysis.txt` unless stated):

| Paper | Report and line |
|---|---|
| Table 7 ("Registered UAQ test with INT8 W8A8 on Q/K/V alone"): ratios UAQ / original at s = 1.5 with 95% CIs and verdicts, mean \|Δlog p\| and KL (k3) | per model, "s = 1.5 (registered)", rows `mad` and `k3`; the Summary at the end |
| same table: the Q/K/V share of the whole-model mismatch | per model, "descriptive", "share of S1's whole-model INT8 mismatch carried by Q/K/V-only INT8", `mad` |
| same table: the whole-model ratio on QuRL's account | "descriptive", "QuRL's account for the whole model", `mad` |
| same table: against the draws | "re-rounding draws", the verdict of the `mad` lines; the draws' mean |
| Section 6.1: the Q/K/V share of the linear weights | `<tag>/int8_qkv_build.jsonl`, `qkv_share_of_linear_weights` (`lm_head` excluded) |
| "Setup": Q/K/V codes and scales identical to the whole-model ones; only the Q/K/V layers quantized; the CUTLASS kernel in every INT8 engine | the "checks:" line per model (from `int8_qkv_same.txt`, `int8_qkv_check.txt` and `kernels.txt`) |
| "Exactness at s = 2": the stored checkpoints exact; the log-probabilities exact, not exact or masked | per model, "s = 2 exactness (registered)" |
| "Exactness at s = 2": the follow-up with torch.compile and CUDA graphs off | `eager/eager_analysis.txt`: the verdict per model and format, and the compiled-variant reading |

The post-hoc observation in the "s = 2" item, that every difference lies in the first three of the 512 responses submitted to the engine, was computed from the score files; no script for it is included. Without `--shuffle`, the scorer submits the responses in the order of `responses.json` and stores their log-probabilities in that order, so these are the first three entries of each score file.

The tests that cover this folder:

```bash
python -m pytest experiments/tests/test_frozen.py
```

`test_frozen.py` checks that `qkv_analysis.py` and `eager_analysis.py` match `experiments/frozen.sha256` and their registration files, that the hashes pinned in `qkv_analysis.py` and `qkv_run.sh` are the manifest's, and that both `--self-test`s pass (`qkv_analysis.py`'s needs numpy). No launch trace covers `qkv_run.sh` or `eager_run.sh`.
