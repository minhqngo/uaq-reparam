#!/usr/bin/env bash
# S1 (paper Section 6, Theorem 1): the step-0 identity test on the H100, with vLLM's CUTLASS INT8 kernel. For one model
# it samples 512 GSM8K responses from the BF16 original, then scores them teacher-forced (vLLM 0.33, venv qurl) under
# the original and UAQ checkpoints at s = 2 and 1.5, in BF16, in vLLM's online FP8 modes and in INT8 W8A8.
#   bash experiments/h100/s1_run.sh <hf_model_id> <tag> [online quant methods...]
#   e.g. bash experiments/h100/s1_run.sh Qwen/Qwen2.5-Math-7B math7b fp8_per_tensor fp8_per_channel
# Outputs: experiments/h100/results/<tag>/ (responses.json, score_<mode>_<variant>.json, summary.txt, ...); the
# checkpoints go to $S1_WORK/<tag> (common/env.sh). Finished scores are skipped, so a re-run resumes.
set -euo pipefail
H100=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$H100/../common/env.sh"
. "$H100/../common/lib.sh"
MODEL_ID=$1; TAG=$2; shift 2
QUANTS=${*:-fp8_per_tensor fp8_per_channel}
E0="$QURL_EXP/e0"
RES="$H100/results/$TAG"
WORK="$S1_WORK/$TAG"
mkdir -p "$RES" "$WORK"
export VLLM_USE_FLASHINFER_SAMPLER=0   # no nvcc on the server for FlashInfer's JIT sampler
PY="$PY_QURL"
LOG="$RES/run.log"
echo "== S1 $MODEL_ID ($TAG) $(date -Is)" | tee -a "$LOG"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader | tee -a "$LOG"

ORIG=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL_ID'))")
[ -d "$WORK/uaq_s1.5" ] || "$PY" "$E0/make_uaq_checkpoints.py" "$MODEL_ID" "$WORK" 1.5 2 | tee "$RES/checkpoints.jsonl"
[ -f "$RES/responses.json" ] || "$PY" "$E0/e0_logprobs.py" generate "$ORIG" "$RES/responses.json" --n 512 >> "$LOG" 2>&1

sc() { score_s1 "$PY" "$LOG" "$@"; }   # sc <model> <responses> <out json> [options]
sc "$ORIG" "$RES/responses.json" "$RES/score_none_orig.json"
sc "$ORIG" "$RES/responses.json" "$RES/score_none_orig_shuffled.json" --shuffle   # BF16 batch-invariance floor
sc "$WORK/uaq_s2" "$RES/responses.json" "$RES/score_none_s2.json"
sc "$WORK/uaq_s1.5" "$RES/responses.json" "$RES/score_none_s1.5.json"
for Q in $QUANTS; do
  QN=${Q//_/-}
  sc "$ORIG" "$RES/responses.json" "$RES/score_${QN}_orig.json" --quant "$Q" \
  && sc "$ORIG" "$RES/responses.json" "$RES/score_${QN}_orig_shuffled.json" --quant "$Q" --shuffle \
  && sc "$WORK/uaq_s2" "$RES/responses.json" "$RES/score_${QN}_s2.json" --quant "$Q" \
  && sc "$WORK/uaq_s1.5" "$RES/responses.json" "$RES/score_${QN}_s1.5.json" --quant "$Q" \
  || { echo "QUANT $Q FAILED (see run.log)" | tee -a "$LOG"; rm -f "$RES/score_${QN}_"*.json; }
done

# INT8 W8A8 (QuRL's scheme): compressed-tensors checkpoints (llm-compressor, venv llmc), scored with the default
# (CUTLASS) INT8 kernel.
[ -d "$WORK/int8_w8a8_s1.5" ] || "$PY_LLMC" "$E0/make_int8_w8a8.py" "$WORK" \
  "orig=$ORIG" "s2=$WORK/uaq_s2" "s1.5=$WORK/uaq_s1.5" >> "$RES/int8_quantize.log" 2>&1
"$PY" "$E0/compare_int8_codes.py" "$WORK" | tee "$RES/int8_codes.txt"
sc "$WORK/int8_w8a8_orig" "$RES/responses.json" "$RES/score_int8-w8a8_orig.json"
sc "$WORK/int8_w8a8_orig" "$RES/responses.json" "$RES/score_int8-w8a8_orig_shuffled.json" --shuffle
sc "$WORK/int8_w8a8_s2" "$RES/responses.json" "$RES/score_int8-w8a8_s2.json"
sc "$WORK/int8_w8a8_s1.5" "$RES/responses.json" "$RES/score_int8-w8a8_s1.5.json"
grep -iE "ScaledMM|Int8.*Kernel|Using .*kernel" "$LOG" | sort | uniq -c | tee "$RES/kernels.txt" || true

"$PY" "$E0/analyze_e0.py" "$RES" | tee "$RES/summary.txt"
echo "== done $(date -Is)" | tee -a "$LOG"
