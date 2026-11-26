#!/usr/bin/env bash
# FP8 determinism check (S1). At 1.5B, FP8's s = 2 runs differed from the original on 0.05-0.23% of tokens although
# every s = 2 rescaling is exact and the batch order was the same. This re-scores the original and s = 2 checkpoints
# under both FP8 modes, again in the same batch order:
#   repeat == first run  -> vLLM's FP8 path is run-to-run deterministic, so s = 2 vs. original is a systematic
#                           (non-homogeneous) step in that path;
#   repeat != first run  -> the FP8 path is not run-to-run deterministic, which explains s = 2 vs. original.
#   bash experiments/h100/repeat_fp8.sh <hf_model_id> <tag>     (after s1_run.sh with the same arguments)
# Outputs: score_<fp8 mode>_{orig,s2}_repeat.json and a refreshed summary.txt in experiments/h100/results/<tag>/
set -euo pipefail
H100=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$H100/../common/env.sh"
. "$H100/../common/lib.sh"
MODEL_ID=$1; TAG=$2
E0="$QURL_EXP/e0"
RES="$H100/results/$TAG"
WORK="$S1_WORK/$TAG"
[ -f "$RES/responses.json" ] && [ -d "$WORK/uaq_s2" ] || { echo "run s1_run.sh $MODEL_ID $TAG first" >&2; exit 1; }
export VLLM_USE_FLASHINFER_SAMPLER=0   # same environment as s1_run.sh
PY="$PY_QURL"
LOG="$RES/repeat_fp8.log"
echo "== repeat_fp8 $MODEL_ID ($TAG) $(date -Is)" | tee -a "$LOG"
ORIG=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL_ID'))")

sc() { score_s1 "$PY" "$LOG" "$@"; }   # as in s1_run.sh
for Q in fp8_per_tensor fp8_per_channel; do
  QN=${Q//_/-}
  sc "$ORIG" "$RES/responses.json" "$RES/score_${QN}_orig_repeat.json" --quant "$Q"
  sc "$WORK/uaq_s2" "$RES/responses.json" "$RES/score_${QN}_s2_repeat.json" --quant "$Q"
done
# Kernel choice and torch.compile cache hits/misses per run (a cache miss that re-autotunes could change numerics).
grep -iE "Selected .*Kernel for|compiled graph|Compiling a graph|cache directory" "$LOG" > "$RES/repeat_fp8_kernels.txt" || true

"$PY" "$E0/analyze_e0.py" "$RES" | tee "$RES/summary.txt"
echo "== done $(date -Is)" | tee -a "$LOG"
