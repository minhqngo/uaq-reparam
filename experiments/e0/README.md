# e0: the rollout tests' scorer and checkpoint scripts, and E0

The Python scripts in this folder do the work of the rollout tests: S1, the rollout-invariance test of Section 6.1, "INT8 rollouts match exactly at s = 2" ([h100/](../h100/README.md)), and the Q/K/V-only test ([qkv/](../qkv/README.md)); X6 and X7 ([rev/](../rev/README.md)) call them too. They are the teacher-forced scorer, the UAQ and INT8 W8A8 checkpoint writers, the INT8 code check and the identity summary. The folder also keeps the drivers of E0, an earlier run of the same test, as they ran. The paper does not use E0's outputs.

| | |
|---|---|
| **Paper** | Through S1: Section 6.1; Appendix C.2, Table 6 ("UAQ on vLLM's quantized kernels"). Through the Q/K/V-only test: Appendix C.2, Table 7 ("Registered UAQ test with INT8 W8A8 on Q/K/V alone"). E0 is not used. |
| **Hardware** | The scorer needs a GPU; the paper's runs used one H100 NVL (94 GB), on which all of S1 takes 14–18 min per model (Appendix C.1, Table "Compute per experiment"). `analyze_e0.py` needs only numpy. |
| **Software** | venv `qurl` (Python 3.12, vLLM 0.33.0, torch 2.14.0+cu132) for the scorer, the UAQ checkpoints and the code check; venv `llmc` (llm-compressor 0.15.0) for `make_int8_w8a8.py`; both from `bash experiments/common/setup.sh venvs`. X7 runs the scorer unchanged on vLLM 0.24 (venv `verl`). |

## How it works

- **`e0_logprobs.py generate <model dir> <out.json> [--n 512]`.** Downloads GSM8K's test file (`grade_school_math/data/test.jsonl` of openai/grade-school-math on GitHub) and takes its first n questions. Each question, followed by a new line and "Please reason step by step.", is a user message under the model's chat template. vLLM samples one response per prompt in BF16: temperature 1, at most 512 new tokens, seed 0. The output holds `prompt_ids` and `response_ids`.
- **`e0_logprobs.py score <model dir> <responses.json> <out.json> [--quant M] [--shuffle] [--seed 0]`.** Submits prompt and response as one sequence and records vLLM's log-probability of each response token (`prompt_logprobs`: teacher forcing), in the order of `responses.json`. `--quant` sets vLLM's `quantization` (default `none`: the checkpoint's own format, e.g. compressed-tensors INT8); `--shuffle` submits the sequences in a fixed random order (seed 123). The engine runs in BF16 with `max_model_len` 1024, no prefix caching and 60% of the GPU's memory, one process per run. The JSON is written atomically; the process then exits with status 0 and skips interpreter finalization, where vLLM's shutdown could abort.
- **`make_uaq_checkpoints.py <hf id> <out root> <s> [<s> ...]`.** Writes `<out root>/uaq_s<s>`: the model with W_Q, W_K, W_V divided by s and every `input_layernorm` gain multiplied by s, computed in FP32 and stored in the source dtype (BF16); biases unchanged; no logit check. Prints one JSON line per s: the number of Q/K/V weights and the shares of their per-channel INT8 and per-tensor FP8 (E4M3) absmax codes that the BF16 re-rounding changes. It is a thin wrapper of `qurl.uaq.make_source_checkpoints`; `python -m qurl.uaq --storage source --model <hf id> --s 1.5 2 --out <out root>` does the same.
- **`make_int8_w8a8.py <out root> <name>=<bf16 dir> ...`** (venv `llmc`). llm-compressor's `oneshot` with `QuantizationModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])`: INT8 weights with static symmetric per-output-channel absmax scales, INT8 activations with dynamic per-token scales, round to nearest, no calibration data. Each input is quantized from its own weights into `<out root>/int8_w8a8_<name>` (compressed-tensors format).
- **`compare_int8_codes.py <work dir>`.** For `int8_w8a8_s2` and `int8_w8a8_s1.5` against `int8_w8a8_orig`: the share of Q/K/V INT8 codes that differ, the largest relative error of the scale against the original's scale / s, and whether every other quantized layer is identical. At s = 2, Theorem 1 predicts equal codes and scales divided exactly by 2.
- **`analyze_e0.py <results dir>`.** Reads every `score_<quant>_<variant>.json`. Per quantizer it compares `orig` with `orig_shuffled`, `orig_repeat`, `s2` and `s1.5`, and the same-order repeats with each other (mean, p99 and max |Δlog p|, share of identical tokens); then it gives each configuration's mean |log μ − log π| and KL(π‖μ) estimate against the BF16 original, `none_orig`.

**E0.** E0 ran the same test earlier, on Qwen2.5-0.5B-Instruct with vLLM 0.33.0: BF16, vLLM's FP8 per-tensor, FP8 per-channel and MXFP8 online modes, and INT8 W8A8 scored on vLLM's Triton INT8 kernel (its INT8 driver disables the CUTLASS kernel). The paper does not use its outputs; S1 ran the test with the CUTLASS INT8 kernel at three model sizes.

## Run it

S1 runs these scripts through `bash experiments/h100/s1_run.sh <hf id> <tag>` ([h100/README.md](../h100/README.md#run-it)), which passes a local snapshot of the model as `<model dir>`. Alone, from the repository root, after the environment setup ([docs/environments.md](../../docs/environments.md)):

```bash
. experiments/common/env.sh               # PY_QURL, PY_LLMC, S1_WORK
export VLLM_USE_FLASHINFER_SAMPLER=0      # as S1's drivers do
"$PY_QURL" -c "from huggingface_hub import snapshot_download as s; print(s('<hf id>'))"   # prints <model dir>
mkdir -p <results>
"$PY_QURL" experiments/e0/make_uaq_checkpoints.py <hf id> <work dir> 1.5 2 > <results>/checkpoints.jsonl
"$PY_QURL" experiments/e0/e0_logprobs.py generate <model dir> <results>/responses.json --n 512
"$PY_QURL" experiments/e0/e0_logprobs.py score <model dir> <results>/responses.json <results>/score_<quant>_<variant>.json [--quant <vLLM method>] [--shuffle]
"$PY_LLMC" experiments/e0/make_int8_w8a8.py <work dir> orig=<model dir> s2=<work dir>/uaq_s2 s1.5=<work dir>/uaq_s1.5
"$PY_QURL" experiments/e0/compare_int8_codes.py <work dir> > <results>/int8_codes.txt
"$PY_QURL" experiments/e0/analyze_e0.py <results> > <results>/summary.txt
```

- `<work dir>` holds the checkpoints (S1 uses `$S1_WORK/<tag>`); a UAQ or INT8 checkpoint is scored by passing its folder as `<model dir>`.
- `make_uaq_checkpoints.py` replaces existing `uaq_s<s>` folders, and the scorer overwrites its output; neither skips finished work (S1's drivers do).
- `generate` needs access to GitHub; models download into the Hugging Face cache (`HF_HOME`) on first use. FlashInfer's sampler, which the export above turns off, needs nvcc.
- `analyze_e0.py` reads the configuration from each file name and splits it at `_`, so the quantizer part must not contain one: S1 writes `fp8-per-tensor` for vLLM's `fp8_per_tensor`.

**E0's drivers** are kept as they ran: `run_e0.sh [hf id] [modes ...]` (UAQ checkpoints, responses, BF16 and online-mode scores, summary), then `repeat_mxfp8.sh` (needs `run_e0.sh`'s MXFP8 scores) and `run_e0_int8.sh`, both for Qwen2.5-0.5B-Instruct. They use `~/venvs/qurl`, `~/venvs/llmc` and `E0_WORK` (default `~/e0_work`) directly instead of [common/env.sh](../common/env.sh), and `run_e0_int8.sh` sets `VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel`. To repeat E0:

```bash
bash experiments/e0/run_e0.sh Qwen/Qwen2.5-0.5B-Instruct fp8_per_tensor fp8_per_channel mxfp8
bash experiments/e0/repeat_mxfp8.sh
bash experiments/e0/run_e0_int8.sh
```

## Files

| File | What it is |
|---|---|
| `e0_logprobs.py` | `generate` the responses; `score` them teacher-forced |
| `make_uaq_checkpoints.py` | UAQ checkpoints in BF16, one per s; a wrapper of `qurl.uaq.make_source_checkpoints` |
| `make_int8_w8a8.py` | compressed-tensors INT8 W8A8 checkpoints with llm-compressor (venv `llmc`) |
| `compare_int8_codes.py` | the INT8 checkpoints' stored Q/K/V codes and scales against the original's |
| `analyze_e0.py` | identity comparisons and mismatch to BF16 → `summary.txt` |
| `run_e0.sh` | E0, as run: UAQ checkpoints, responses, BF16 and online-mode scores, summary |
| `repeat_mxfp8.sh` | E0, as run: a same-order repeat of the original under MXFP8 |
| `run_e0_int8.sh` | E0, as run: INT8 W8A8 checkpoints, code check, Triton INT8 scores, summary |

No file in this folder is frozen.

## Outputs

- Run alone, the scripts write where their arguments say: `checkpoints.jsonl` (per s: `s`, `dir`, `qkv_weights`, `int8_per_channel_codes_changed_frac`, `fp8_per_tensor_codes_changed_frac`), `responses.json`, `score_<quant>_<variant>.json` (`model`, `quant`, `vllm_quant`, `shuffle`, and `logprobs`: per response, the log-probability of each response token), `int8_codes.txt` and `summary.txt`; the checkpoints `uaq_s<s>` and `int8_w8a8_<name>` go to `<work dir>`.
- Through S1, the outputs are in `experiments/h100/results/<tag>/` and the checkpoints in `$S1_WORK/<tag>/` ([h100/README.md](../h100/README.md#outputs)).
- E0's drivers write into this folder: `experiments/e0/results/` (responses, scores, `checkpoints.jsonl`, `int8_codes.txt`, `summary.txt`, `repeat_mxfp8_orig.json`) and the logs `experiments/e0/results_*.log`; their checkpoints go to `$E0_WORK`.

## Analysis

E0 has no numbers in the paper; S1's are computed as described in [h100/README.md](../h100/README.md#analysis). The scripts' part in S1 is checked by:

```bash
python -m pytest qurl/tests/test_as_run_uaq.py
bash experiments/tests/shell/trace.sh s1_run s1_repeat_fp8
```

- `test_as_run_uaq.py` builds BF16 UAQ checkpoints of a tiny model three ways: with the as-run `make_uaq_checkpoints.py` (in [`as_run/`](../../as_run/README.md), or `QURL_AS_RUN_DIR`), with `qurl.uaq.make_source_checkpoints` and with this wrapper. The files and the printed JSON lines must be identical.
- `trace.sh` checks that S1's drivers call these scripts as the as-run drivers did.
- The other files of this folder are identical to their as-run copies in `as_run/experiments/e0/`. No test covers E0's drivers.
