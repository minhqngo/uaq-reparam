#!/usr/bin/env bash
# QKV addendum (README.md, "Addendum: the s = 2 check in eager mode"): S1's scorer with torch.compile and CUDA graphs
# off (eager_score.py) for the original, s = 2 and a same-order repeat of the original, in BF16 and Q/K/V-only INT8,
# at 0.5B, 1.5B and 7B. Reuses the main run's Q/K/V-only checkpoints (~/qkv_work/<tag>) and S1's UAQ checkpoints;
# missing ones are rebuilt as in qkv_run.sh.
#   bash ~/qurl/qkv/eager_run.sh           run or resume (about 20 minutes)
#   bash ~/qurl/qkv/eager_run.sh --list    what is done
# Outputs in ~/qurl/qkv/results/eager/: <tag>/score_<none|int8-qkv>_<orig|s2|orig_repeat>.json, <tag>/eager_check.txt,
#   <tag>/int8_qkv_check.txt, <tag>/run.log, manifest.txt, progress.log, eager_analysis.txt, done.
# Overrides (smoke tests): QKV_DIR E0_DIR H100_DIR S1_RESULTS S1_WORK QKV_WORK QKV_RESULTS VENVS QKV_MODELS
#   QKV_GPU_WAIT, and QKV_EAGER_SCORER (a stand-in for eager_score.py).
set -euo pipefail
export LC_NUMERIC=C
QKV_DIR=${QKV_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
E0_DIR=${E0_DIR:-$HOME/qurl/e0}
H100_DIR=${H100_DIR:-$HOME/qurl/h100}
S1_RESULTS=${S1_RESULTS:-$H100_DIR/results}
S1_WORK=${S1_WORK:-$HOME/e0_work}
WORK_ROOT=${QKV_WORK:-$HOME/qkv_work}
MAIN_RESULTS=${QKV_RESULTS:-$QKV_DIR/results}
OUT_ROOT="$MAIN_RESULTS/eager"
VENVS=${VENVS:-$HOME/venvs}
PY="$VENVS/qurl/bin/python"      # S1's stack, vLLM 0.33
LLMC="$VENVS/llmc/bin/python"    # llm-compressor, only if a Q/K/V-only checkpoint must be rebuilt
SCORER=${QKV_EAGER_SCORER:-$QKV_DIR/eager_score.py}
REG_MODELS="qwen0.5b-instruct=Qwen/Qwen2.5-0.5B-Instruct math1.5b=Qwen/Qwen2.5-Math-1.5B math7b=Qwen/Qwen2.5-Math-7B"
MODELS=${QKV_MODELS:-$REG_MODELS}
GPU_WAIT=${QKV_GPU_WAIT:-1200}
RUNS="none_orig none_s2 none_orig_repeat int8-qkv_orig int8-qkv_s2 int8-qkv_orig_repeat"
declare -A RESP_SHA=(
  [qwen0.5b-instruct]=b50f555ec0bd7b6b8636170978904d5f120e094a2a063b8e6678c57e48b91f4d
  [math1.5b]=4e73019d9df113e70ef798a594fe1726326c71db7f38c7a94b430867e2ff0d30
  [math7b]=5555363af1748a3e566fa42fff2e50f8bb6fd38757df9eb9763543e4aafe8a13
)
export VLLM_USE_FLASHINFER_SAMPLER=0   # as in S1
mkdir -p "$OUT_ROOT"
PROG="$OUT_ROOT/progress.log"
TAG=- LOGF="$PROG" RESP=- ORIG=-

log() { echo "[$(date -Is)] $*" | tee -a "$PROG" >&2; }

if [ "${1:-}" = "--list" ]; then
  for spec in $MODELS; do
    tag=${spec%%=*}; r="$OUT_ROOT/$tag"; n=0; miss=""
    for k in $RUNS; do if [ -s "$r/score_$k.json" ]; then n=$((n + 1)); else miss="$miss $k"; fi; done
    echo "$tag: $n/6 eager scores${miss:+ (missing:$miss)}$([ -f "$r/done" ] && echo ', done')"
  done
  if [ -f "$OUT_ROOT/done" ]; then echo "eager addendum $(cat "$OUT_ROOT/done")"; fi
  exit 0
fi

# ------------------------------------------------------------------------------------------- helpers (as qkv_run.sh)
complete_ckpt() { [ -f "$1/config.json" ] && compgen -G "$1/*.safetensors" > /dev/null; }

snapshot() {
  "$PY" - "$1" 2>/dev/null <<'EOF' | tail -1
import sys
from huggingface_hub import snapshot_download
try:
    print(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    print(snapshot_download(sys.argv[1]))
EOF
}

check_resp() {
  local got
  [ -s "$RESP" ] || { log "$TAG: S1's responses are missing ($RESP): skipping this model"; return 1; }
  got=$(sha256sum "$RESP" | cut -d' ' -f1)
  [ "$got" = "${RESP_SHA[$TAG]:-none}" ] || { log "$TAG: responses SHA-256 $got is not S1's: skipping this model"; return 1; }
  echo "$got  responses.json" > "$OUT_ROOT/$TAG/responses.sha256"
}

uaq_s2() {      # S1's UAQ s = 2 checkpoint if complete, else the main run's rebuild, else rebuilt now
  local mid=$1 d="$S1_WORK/$TAG/uaq_s2"
  if complete_ckpt "$d"; then echo "$d"; return 0; fi
  d="$WORK_ROOT/$TAG/uaq_s2"
  if [ ! -f "$d/.qkv_complete" ]; then
    log "$TAG: rebuilding uaq_s2 with S1's make_uaq_checkpoints.py"
    rm -rf "$d"
    HF_HUB_OFFLINE=1 "$PY" "$E0_DIR/make_uaq_checkpoints.py" "$mid" "$WORK_ROOT/$TAG" 2 >> "$LOGF" 2>&1 \
      && complete_ckpt "$d" && touch "$d/.qkv_complete" || { log "$TAG: building uaq_s2 failed (see run.log)"; return 1; }
  fi
  echo "$d"
}

build_qkv() {   # build_qkv <dir> <name>=<bf16_dir> ...: the missing Q/K/V-only INT8 checkpoints
  local dir=$1 spec todo=()
  shift
  for spec in "$@"; do [ -f "$dir/int8_qkv_${spec%%=*}/qkv_build.json" ] || todo+=("$spec"); done
  if [ ${#todo[@]} -gt 0 ]; then
    log "$TAG: building Q/K/V-only INT8 checkpoints: ${todo[*]%%=*}"
    "$LLMC" "$QKV_DIR/make_int8_qkv.py" "$dir" "${todo[@]}" >> "$LOGF" 2>&1 || true
  fi
  for spec in "$@"; do
    [ -f "$dir/int8_qkv_${spec%%=*}/qkv_build.json" ] || { log "$TAG: building int8_qkv_${spec%%=*} failed"; return 1; }
  done
}

layer_check() { # as in qkv_run.sh: vLLM must quantize every qkv_proj and nothing else
  local out=$1 raw rc=0
  shift
  raw=$(CUDA_VISIBLE_DEVICES= "$PY" "$QKV_DIR/check_int8_qkv.py" layers "$@" 2>> "$LOGF") || rc=$?
  printf '%s\n' "$raw" | grep -E "^(PASS|FAIL) " >> "$out" || true
  [ "$rc" -eq 0 ] && ! printf '%s\n' "$raw" | grep -q "^FAIL "
}

sc() {          # sc <model dir> <name> [--shuffle]: one eager scoring; skip if done, retry once
  local model=$1 out="$OUT_ROOT/$TAG/score_$2.json" try
  shift 2
  [ -s "$out" ] && return 0
  for try in 1 2; do
    echo "== score $(basename "$out") model=$model opts=$* try=$try $(date -Is)" >> "$LOGF"
    "$PY" "$SCORER" "$E0_DIR" "$model" "$RESP" "$out" "$@" >> "$LOGF" 2>&1 || true
    if [ -s "$out" ]; then log "$TAG: scored $(basename "$out") (eager)"; return 0; fi
    log "$TAG: scoring $(basename "$out") failed (try $try; see run.log)"
    sleep 20
  done
  return 1
}

eager_check() { # eager_check <log>: per scoring run, EAGER if enforce_eager=True and no compile or CUDA-graph capture
  awk '
    function report() {
      printf "%s %s enforce_eager=%s compile_or_cudagraph=%s\n", (eager && !comp) ? "EAGER" : "NOT-EAGER", name,
             eager ? "True" : "no", comp ? "yes" : "no"
    }
    /^== score / { if (name != "") report(); name = $3; eager = 0; comp = 0; next }
    /enforce_eager=True/ { eager = 1 }
    /Compiling a graph|Directly load AOT|torch\.compile took|Capturing CUDA graphs|Using cache directory/ { comp = 1 }
    END { if (name != "") report() }
  ' "$1"
}

run_model() {
  local mid=$1 res="$OUT_ROOT/$TAG" work="$WORK_ROOT/$TAG" u2
  [ -f "$res/done" ] && { log "$TAG: done (skip)"; return 0; }
  mkdir -p "$res" "$work"
  LOGF="$res/run.log"; RESP="$S1_RESULTS/$TAG/responses.json"
  log "== $TAG ($mid): eager s = 2 check"
  check_resp || return 1
  ORIG=$(snapshot "$mid") || true
  [ -n "$ORIG" ] && [ -d "$ORIG" ] || { log "$TAG: $mid is not in the Hugging Face cache and could not be downloaded"; return 1; }
  u2=$(uaq_s2 "$mid") || return 1
  build_qkv "$work" "orig=$ORIG" "s2=$u2" || return 1
  : > "$res/int8_qkv_check.txt"
  layer_check "$res/int8_qkv_check.txt" "$work/int8_qkv_orig" "$work/int8_qkv_s2" \
    || { log "$TAG: vLLM layer check FAILED (int8_qkv_check.txt): stopping this model"; return 1; }
  sc "$ORIG" none_orig \
    && sc "$u2" none_s2 \
    && sc "$ORIG" none_orig_repeat \
    && sc "$work/int8_qkv_orig" int8-qkv_orig \
    && sc "$work/int8_qkv_s2" int8-qkv_s2 \
    && sc "$work/int8_qkv_orig" int8-qkv_orig_repeat \
    || { log "$TAG: incomplete; run again to resume"; return 1; }
  eager_check "$LOGF" > "$res/eager_check.txt"
  if grep -q "^NOT-EAGER" "$res/eager_check.txt"; then log "$TAG: WARNING: a scoring was not eager (eager_check.txt)"; fi
  touch "$res/done"
  log "$TAG: done"
}

# -------------------------------------------------------------------------------------------------------- main
mkdir -p "$WORK_ROOT"
ok=1
for f in "$E0_DIR/e0_logprobs.py" "$E0_DIR/make_uaq_checkpoints.py" "$SCORER" "$QKV_DIR/make_int8_qkv.py" \
         "$QKV_DIR/check_int8_qkv.py" "$QKV_DIR/eager_analysis.py"; do
  [ -f "$f" ] || { log "missing $f"; ok=0; }
done
[ -x "$PY" ] || { log "missing $PY"; ok=0; }
(cd "$QKV_DIR" && sha256sum -c --quiet registration_eager.sha256) >> "$PROG" 2>&1 \
  || { log "eager_analysis.py is not the registered (frozen) file, see registration_eager.sha256: stopping"; ok=0; }
[ "$ok" = 1 ] || exit 1
t=0
while [ "$GPU_WAIT" -gt 0 ] && nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; do
  [ $t -eq 0 ] && log "waiting for the GPU (another process is using it)"
  t=$((t + 30))
  [ $t -le "$GPU_WAIT" ] || { log "the GPU is still busy after $GPU_WAIT s: stopping"; exit 1; }
  sleep 30
done
{
  echo "QKV eager addendum manifest (eager_run.sh), started $(date -Is)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  CUDA_VISIBLE_DEVICES= "$PY" -c "import vllm, torch; print('scoring (qurl venv): vllm', vllm.__version__, '| torch', torch.__version__)" 2>/dev/null | grep "^scoring" || true
  echo "settings: models $MODELS | scorer $(basename "$SCORER")"
  (cd "$E0_DIR" && md5sum e0_logprobs.py make_uaq_checkpoints.py)
  md5sum "$SCORER" | sed "s#  .*/#  #"
  (cd "$QKV_DIR" && md5sum make_int8_qkv.py check_int8_qkv.py eager_analysis.py eager_run.sh)
} >> "$OUT_ROOT/manifest.txt" 2>&1

failed=()
for spec in $MODELS; do TAG=${spec%%=*}; run_model "${spec#*=}" || failed+=("$TAG"); done
TAG=- LOGF="$PROG"
args=()
if [ "$MODELS" != "$REG_MODELS" ]; then args+=(--models); for spec in $MODELS; do args+=("${spec%%=*}"); done; fi
"$PY" -I "$QKV_DIR/eager_analysis.py" --results "$MAIN_RESULTS" "${args[@]}" > /dev/null 2>> "$PROG" \
  || log "eager_analysis.py failed (see progress.log); the data are not affected"
if [ ${#failed[@]} -eq 0 ]; then
  echo "complete $(date -Is)" > "$OUT_ROOT/done"
  log "eager addendum complete; registered analysis in $OUT_ROOT/eager_analysis.txt"
else
  log "eager addendum not complete: ${failed[*]}; run the same command again to resume"
  exit 1
fi
