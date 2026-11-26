#!/usr/bin/env bash
# QKV (README.md): S1's rollout test with INT8 W8A8 on q_proj, k_proj and v_proj only, every other linear layer in
# BF16. Reuses S1's scripts unchanged (~/qurl/e0, ~/qurl/h100/analyze_s1.py) and S1's responses and checkpoints.
#   bash ~/qurl/qkv/qkv_run.sh           run or resume: stage A for each model, then the re-rounding draws (stage B)
#   bash ~/qurl/qkv/qkv_run.sh --list    what is done
# Stage A per model: BF16 none_{orig,s2,s1.5}; Q/K/V-only INT8 int8-qkv_{orig,s2,orig_repeat,s1.5,orig_shuffled};
#   S1's whole-model INT8 int8-w8a8_orig; then S1's analyze_e0.py and analyze_s1.py on the folder.
# Stage B per model (secondary): UAQ at s = 1.45 ... 1.55 without 1.5 (as X6), each built, checked, scored in BF16
#   and int8-qkv, and deleted, one at a time.
# Outputs: ~/qurl/qkv/results/<tag>/ (S1's layout) and <tag>/draws/, manifest.txt, progress.log, qkv_analysis.txt,
#   qkv_summary.json, done. Checkpoints in ~/qkv_work/<tag>/ (rm -rf ~/qkv_work once the analysis is done).
# Overrides (smoke tests): QKV_DIR E0_DIR H100_DIR REV_DIR S1_RESULTS S1_WORK QKV_WORK QKV_RESULTS VENVS,
#   QKV_MODELS ("tag=hf_id ..."), QKV_DRAW_LIST, QKV_DRAWS (0: stage A only), QKV_GPU_WAIT (seconds; 0: no check).
set -euo pipefail
export LC_NUMERIC=C
QKV_DIR=${QKV_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
E0_DIR=${E0_DIR:-$HOME/qurl/e0}
H100_DIR=${H100_DIR:-$HOME/qurl/h100}
REV_DIR=${REV_DIR:-$HOME/qurl/rev}
S1_RESULTS=${S1_RESULTS:-$H100_DIR/results}
S1_WORK=${S1_WORK:-$HOME/e0_work}
WORK_ROOT=${QKV_WORK:-$HOME/qkv_work}
OUT_ROOT=${QKV_RESULTS:-$QKV_DIR/results}
VENVS=${VENVS:-$HOME/venvs}
PY="$VENVS/qurl/bin/python"      # S1's stack, vLLM 0.33: scoring, UAQ checkpoints, checks, analyses
LLMC="$VENVS/llmc/bin/python"    # llm-compressor: INT8 checkpoints
REG_MODELS="qwen0.5b-instruct=Qwen/Qwen2.5-0.5B-Instruct math1.5b=Qwen/Qwen2.5-Math-1.5B math7b=Qwen/Qwen2.5-Math-7B"
REG_DRAWS="1.45 1.46 1.47 1.48 1.49 1.51 1.52 1.53 1.54 1.55"
MODELS=${QKV_MODELS:-$REG_MODELS}
DRAW_LIST=${QKV_DRAW_LIST:-$REG_DRAWS}
DO_DRAWS=${QKV_DRAWS:-1}
GPU_WAIT=${QKV_GPU_WAIT:-1200}
A_RUNS="none_orig none_s2 none_s1.5 int8-qkv_orig int8-qkv_s2 int8-qkv_orig_repeat int8-qkv_s1.5 int8-qkv_orig_shuffled int8-w8a8_orig"
declare -A RESP_SHA=(
  [qwen0.5b-instruct]=b50f555ec0bd7b6b8636170978904d5f120e094a2a063b8e6678c57e48b91f4d
  [math1.5b]=4e73019d9df113e70ef798a594fe1726326c71db7f38c7a94b430867e2ff0d30
  [math7b]=5555363af1748a3e566fa42fff2e50f8bb6fd38757df9eb9763543e4aafe8a13
)
export VLLM_USE_FLASHINFER_SAMPLER=0   # as in S1: no nvcc on the server for FlashInfer's JIT sampler
mkdir -p "$OUT_ROOT"
PROG="$OUT_ROOT/progress.log"
TAG=- LOGF="$PROG" RESP=- ORIG=- WHOLE=-

log() { echo "[$(date -Is)] $*" | tee -a "$PROG" >&2; }

if [ "${1:-}" = "--list" ]; then
  for spec in $MODELS; do
    tag=${spec%%=*}; r="$OUT_ROOT/$tag"; n=0; miss=""; nd=0; nt=0
    for k in $A_RUNS; do if [ -s "$r/score_$k.json" ]; then n=$((n + 1)); else miss="$miss $k"; fi; done
    for s in $DRAW_LIST; do
      nt=$((nt + 1))
      if [ -s "$r/draws/score_none_s$s.json" ] && [ -s "$r/draws/score_int8-qkv_s$s.json" ]; then nd=$((nd + 1)); fi
    done
    echo "$tag: stage A $n/9 scores${miss:+ (missing:$miss)}$([ -f "$r/A.done" ] && echo ', done'); draws $nd/$nt$([ -f "$r/draws/B.done" ] && echo ', done')"
  done
  if [ -f "$OUT_ROOT/done" ]; then echo "QKV $(cat "$OUT_ROOT/done")"; fi
  exit 0
fi

# ---------------------------------------------------------------------------------------------------- helpers
complete_ckpt() { [ -f "$1/config.json" ] && compgen -G "$1/*.safetensors" > /dev/null; }
model_gb() { du -sL --block-size=1G "$1" 2>/dev/null | cut -f1; }
src_of() { case "$1" in "$S1_WORK"/*) echo "S1's" ;; "$WORK_ROOT"/*) echo "rebuilt" ;; *) echo "hub snapshot" ;; esac; }

need_disk() {   # need_disk <GB>: enough free space for checkpoints?
  local free
  free=$(df -BG --output=avail "$WORK_ROOT" | tail -1 | tr -dc '0-9')
  [ "$free" -ge "$1" ] || { log "$TAG: only $free GB free in $WORK_ROOT, need $1 GB: stopping"; return 1; }
}

snapshot() {    # local snapshot of a hub model (downloaded only if absent)
  "$PY" - "$1" 2>/dev/null <<'EOF' | tail -1
import sys
from huggingface_hub import snapshot_download
try:
    print(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    print(snapshot_download(sys.argv[1]))
EOF
}

check_resp() {  # S1's responses for the model, with S1's SHA-256
  local got
  [ -s "$RESP" ] || { log "$TAG: S1's responses are missing ($RESP): skipping this model"; return 1; }
  got=$(sha256sum "$RESP" | cut -d' ' -f1)
  [ "$got" = "${RESP_SHA[$TAG]:-none}" ] || { log "$TAG: responses SHA-256 $got is not S1's: skipping this model"; return 1; }
  echo "$got  responses.json" > "$OUT_ROOT/$TAG/responses.sha256"
}

uaq_ckpt() {    # uaq_ckpt <hf_id> <s>: prints S1's UAQ checkpoint if complete, else rebuilds it with S1's script
  local mid=$1 s=$2 d="$S1_WORK/$TAG/uaq_s$2"
  if complete_ckpt "$d"; then echo "$d"; return 0; fi
  d="$WORK_ROOT/$TAG/uaq_s$s"
  if [ ! -f "$d/.qkv_complete" ]; then
    log "$TAG: S1's uaq_s$s is missing: rebuilding it with S1's make_uaq_checkpoints.py"
    rm -rf "$d"
    HF_HUB_OFFLINE=1 "$PY" "$E0_DIR/make_uaq_checkpoints.py" "$mid" "$WORK_ROOT/$TAG" "$s" \
      >> "$OUT_ROOT/$TAG/checkpoints.jsonl" 2>> "$LOGF" && complete_ckpt "$d" && touch "$d/.qkv_complete" \
      || { log "$TAG: building uaq_s$s failed (see run.log)"; return 1; }
  fi
  echo "$d"
}

build_qkv() {   # build_qkv <dir> <name>=<bf16_dir> ...: builds the missing Q/K/V-only INT8 checkpoints in <dir>
  local dir=$1 spec todo=()
  shift
  for spec in "$@"; do [ -f "$dir/int8_qkv_${spec%%=*}/qkv_build.json" ] || todo+=("$spec"); done
  if [ ${#todo[@]} -gt 0 ]; then
    log "$TAG: building Q/K/V-only INT8 checkpoints: ${todo[*]%%=*}"
    "$LLMC" "$QKV_DIR/make_int8_qkv.py" "$dir" "${todo[@]}" >> "$LOGF" 2>&1 || true
  fi
  for spec in "$@"; do
    [ -f "$dir/int8_qkv_${spec%%=*}/qkv_build.json" ] \
      || { log "$TAG: building int8_qkv_${spec%%=*} failed (see $LOGF)"; return 1; }
  done
}

layer_check() { # layer_check <out file> <ckpt> ...: appends vLLM's PASS/FAIL lines; fails unless all pass
  local out=$1 raw rc=0
  shift
  raw=$(CUDA_VISIBLE_DEVICES= "$PY" "$QKV_DIR/check_int8_qkv.py" layers "$@" 2>> "$LOGF") || rc=$?
  printf '%s\n' "$raw" | grep -E "^(PASS|FAIL) " >> "$out" || true
  [ "$rc" -eq 0 ] && ! printf '%s\n' "$raw" | grep -q "^FAIL "
}

sc() {          # sc <model dir> <out json> [e0_logprobs.py score options]: S1's scorer; skip if done, retry once
  local model=$1 out=$2 try
  shift 2
  [ -s "$out" ] && return 0
  for try in 1 2; do
    echo "== score $(basename "$out") model=$model opts=$* try=$try $(date -Is)" >> "$LOGF"
    "$PY" "$E0_DIR/e0_logprobs.py" score "$model" "$RESP" "$out" "$@" >> "$LOGF" 2>&1 || true
    if [ -s "$out" ]; then log "$TAG: scored $(basename "$out")"; return 0; fi
    log "$TAG: scoring $(basename "$out") failed (try $try; see run.log)"
    sleep 20
  done
  return 1
}

kernels() {     # kernels <log> <out>: which vLLM version and linear kernels each score run used (as X7)
  grep -E "^== score |Selected [A-Za-z0-9]+ for [A-Za-z0-9]+|Initializing a V1 LLM engine \(v" "$1" \
    | sed -E 's/^.*(Selected [A-Za-z0-9]+ for [A-Za-z0-9]+).*$/  \1/; s/^.*Initializing a V1 LLM engine \((v[^)]*)\).*$/  vLLM \1/; s/ model=.*$//' \
    > "$2" || true
}

# ------------------------------------------------------------------------------------------------------ stages
stage_a() {
  local mid=$1 res="$OUT_ROOT/$TAG" work="$WORK_ROOT/$TAG" u2 u15 w v size
  [ -f "$res/A.done" ] && { log "$TAG: stage A done (skip)"; return 0; }
  mkdir -p "$res" "$work"
  LOGF="$res/run.log"; RESP="$S1_RESULTS/$TAG/responses.json"
  log "== $TAG ($mid): stage A"
  check_resp || return 1
  ORIG=$(snapshot "$mid") || true
  [ -n "$ORIG" ] && [ -d "$ORIG" ] || { log "$TAG: $mid is not in the Hugging Face cache and could not be downloaded"; return 1; }
  size=$(model_gb "$ORIG")
  need_disk $((3 * size + 20)) || return 1
  u2=$(uaq_ckpt "$mid" 2) || return 1
  u15=$(uaq_ckpt "$mid" 1.5) || return 1
  # S1's whole-model INT8 checkpoint of the original (re-scored for the share), else rebuilt with S1's script
  w="$S1_WORK/$TAG/int8_w8a8_orig"
  if ! complete_ckpt "$w"; then
    w="$work/int8_w8a8_orig"
    if [ ! -f "$w/.qkv_complete" ]; then
      log "$TAG: S1's int8_w8a8_orig is missing: rebuilding it with S1's make_int8_w8a8.py"
      rm -rf "$w"
      "$LLMC" "$E0_DIR/make_int8_w8a8.py" "$work" "orig=$ORIG" >> "$LOGF" 2>&1 && complete_ckpt "$w" \
        && touch "$w/.qkv_complete" || { log "$TAG: building int8_w8a8_orig failed (see run.log)"; return 1; }
    fi
  fi
  WHOLE=$w
  echo "$TAG: uaq_s2 $(src_of "$u2"), uaq_s1.5 $(src_of "$u15"), whole-model INT8 $(src_of "$w"); ${size} GB" \
    >> "$OUT_ROOT/manifest.txt"

  build_qkv "$work" "orig=$ORIG" "s2=$u2" "s1.5=$u15" || return 1
  for v in orig s2 s1.5; do cat "$work/int8_qkv_$v/qkv_build.json"; echo; done > "$res/int8_qkv_build.jsonl"
  : > "$res/int8_qkv_check.txt"
  layer_check "$res/int8_qkv_check.txt" "$work/int8_qkv_orig" "$work/int8_qkv_s2" "$work/int8_qkv_s1.5" \
    || { log "$TAG: vLLM layer check FAILED (int8_qkv_check.txt): stopping this model"; return 1; }
  CUDA_VISIBLE_DEVICES= "$PY" "$QKV_DIR/check_int8_qkv.py" codes "$work/int8_qkv_orig" "$work/int8_qkv_s2=2" \
    "$work/int8_qkv_s1.5=1.5" 2>> "$LOGF" | grep "^codes " > "$res/int8_qkv_codes.txt" \
    || log "$TAG: the stored-code comparison failed (see run.log)"
  : > "$res/int8_qkv_same.txt"
  for v in orig s2 s1.5; do
    if [ "$v" = orig ]; then w=$WHOLE; else w="$S1_WORK/$TAG/int8_w8a8_$v"; fi
    complete_ckpt "$w" || continue
    CUDA_VISIBLE_DEVICES= "$PY" "$QKV_DIR/check_int8_qkv.py" same "$work/int8_qkv_$v" "$w" 2>> "$LOGF" \
      | grep "^same " >> "$res/int8_qkv_same.txt" || log "$TAG: the comparison with S1's int8_w8a8_$v failed"
  done
  mkdir -p "$work/links"       # S1's own code check expects <dir>/int8_w8a8_{orig,s2,s1.5}
  for v in orig s2 s1.5; do ln -sfn "$work/int8_qkv_$v" "$work/links/int8_w8a8_$v"; done
  "$PY" "$E0_DIR/compare_int8_codes.py" "$work/links" > "$res/int8_codes.txt" 2>> "$LOGF" \
    || log "$TAG: compare_int8_codes.py failed"

  sc "$ORIG" "$res/score_none_orig.json" \
    && sc "$u2" "$res/score_none_s2.json" \
    && sc "$u15" "$res/score_none_s1.5.json" \
    && sc "$work/int8_qkv_orig" "$res/score_int8-qkv_orig.json" \
    && sc "$work/int8_qkv_s2" "$res/score_int8-qkv_s2.json" \
    && sc "$work/int8_qkv_orig" "$res/score_int8-qkv_orig_repeat.json" \
    && sc "$work/int8_qkv_s1.5" "$res/score_int8-qkv_s1.5.json" \
    && sc "$work/int8_qkv_orig" "$res/score_int8-qkv_orig_shuffled.json" --shuffle \
    && sc "$WHOLE" "$res/score_int8-w8a8_orig.json" \
    || { log "$TAG: stage A incomplete; run again to resume"; return 1; }
  kernels "$LOGF" "$res/kernels.txt"
  "$PY" -I "$E0_DIR/analyze_e0.py" "$res" > "$res/summary.txt" 2>> "$LOGF" || log "$TAG: analyze_e0.py failed"
  "$PY" -I "$H100_DIR/analyze_s1.py" "$res" > "$res/s1_analysis.txt" 2>> "$LOGF" || log "$TAG: analyze_s1.py failed"
  touch "$res/A.done"
  log "$TAG: stage A done"
}

stage_b() {
  local mid=$1 res="$OUT_ROOT/$TAG" dres="$OUT_ROOT/$TAG/draws" dwork="$WORK_ROOT/$TAG/draws" s nm size
  [ -f "$dres/B.done" ] && { log "$TAG: draws done (skip)"; return 0; }
  [ -f "$res/A.done" ] || { log "$TAG: the draws need stage A first: skipping"; return 1; }
  mkdir -p "$dres"
  LOGF="$dres/run.log"; RESP="$S1_RESULTS/$TAG/responses.json"
  log "== $TAG ($mid): re-rounding draws"
  check_resp || return 1
  ORIG=$(snapshot "$mid") || true
  size=$(model_gb "$ORIG")
  for s in $DRAW_LIST; do
    nm="s$s"
    if [ -s "$dres/score_none_$nm.json" ] && [ -s "$dres/score_int8-qkv_$nm.json" ]; then continue; fi
    need_disk $((2 * size + 20)) || return 1
    rm -rf "$dwork"
    mkdir -p "$dwork"
    log "$TAG: draw s = $s"
    HF_HUB_OFFLINE=1 "$PY" "$E0_DIR/make_uaq_checkpoints.py" "$mid" "$dwork" "$s" >> "$dres/checkpoints.jsonl" \
      2>> "$LOGF" && complete_ckpt "$dwork/uaq_$nm" || { log "$TAG: building uaq_$nm failed (see draws/run.log)"; return 1; }
    build_qkv "$dwork" "$nm=$dwork/uaq_$nm" || return 1
    { cat "$dwork/int8_qkv_$nm/qkv_build.json"; echo; } >> "$dres/int8_qkv_build.jsonl"
    layer_check "$dres/int8_qkv_check.txt" "$dwork/int8_qkv_$nm" \
      || { log "$TAG: vLLM layer check FAILED for int8_qkv_$nm: stopping the draws"; return 1; }
    sc "$dwork/uaq_$nm" "$dres/score_none_$nm.json" && sc "$dwork/int8_qkv_$nm" "$dres/score_int8-qkv_$nm.json" \
      || { log "$TAG: draw $nm incomplete; run again to resume"; return 1; }
    rm -rf "$dwork"
  done
  kernels "$LOGF" "$dres/kernels.txt"
  touch "$dres/B.done"
  log "$TAG: draws done"
}

# -------------------------------------------------------------------------------------------------------- main
mkdir -p "$WORK_ROOT"
ok=1
for f in "$E0_DIR/e0_logprobs.py" "$E0_DIR/make_uaq_checkpoints.py" "$E0_DIR/make_int8_w8a8.py" \
         "$E0_DIR/compare_int8_codes.py" "$E0_DIR/analyze_e0.py" "$H100_DIR/analyze_s1.py" "$REV_DIR/x6_analysis.py" \
         "$QKV_DIR/make_int8_qkv.py" "$QKV_DIR/check_int8_qkv.py" "$QKV_DIR/qkv_analysis.py"; do
  [ -f "$f" ] || { log "missing $f"; ok=0; }
done
for f in "$PY" "$LLMC"; do [ -x "$f" ] || { log "missing $f"; ok=0; }; done
(cd "$QKV_DIR" && sha256sum -c --quiet registration.sha256) >> "$PROG" 2>&1 \
  || { log "qkv_analysis.py is not the registered (frozen) file, see registration.sha256: stopping"; ok=0; }
[ "$ok" = 1 ] || exit 1
t=0
while [ "$GPU_WAIT" -gt 0 ] && nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; do
  [ $t -eq 0 ] && log "waiting for the GPU (another process is using it)"
  t=$((t + 30))
  [ $t -le "$GPU_WAIT" ] || { log "the GPU is still busy after $GPU_WAIT s: stopping"; exit 1; }
  sleep 30
done
{
  echo "QKV manifest (qkv_run.sh), started $(date -Is)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  CUDA_VISIBLE_DEVICES= "$PY" -c "import vllm, torch, transformers; print('scoring (qurl venv): vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__)" 2>/dev/null | grep "^scoring" || true
  "$LLMC" -c "import llmcompressor, compressed_tensors as c, torch; print('builder (llmc venv): llmcompressor', llmcompressor.__version__, '| compressed-tensors', c.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available())" 2>/dev/null | grep "^builder" || true
  echo "settings: models $MODELS | draws $([ "$DO_DRAWS" = 1 ] && echo "$DRAW_LIST" || echo none)"
  (cd "$E0_DIR" && md5sum e0_logprobs.py make_uaq_checkpoints.py make_int8_w8a8.py compare_int8_codes.py analyze_e0.py)
  (cd "$H100_DIR" && md5sum analyze_s1.py)
  (cd "$QKV_DIR" && md5sum make_int8_qkv.py check_int8_qkv.py qkv_analysis.py qkv_run.sh)
  echo "free disk for checkpoints: $(df -BG --output=avail "$WORK_ROOT" | tail -1 | tr -d ' ')"
} >> "$OUT_ROOT/manifest.txt" 2>&1

failed=()
for spec in $MODELS; do TAG=${spec%%=*}; stage_a "${spec#*=}" || failed+=("$TAG (stage A)"); done
if [ "$DO_DRAWS" = 1 ]; then
  for spec in $MODELS; do TAG=${spec%%=*}; stage_b "${spec#*=}" || failed+=("$TAG (draws)"); done
fi
TAG=- LOGF="$PROG"
args=()
if [ "$MODELS" != "$REG_MODELS" ]; then args+=(--models); for spec in $MODELS; do args+=("${spec%%=*}"); done; fi
if [ "$DRAW_LIST" != "$REG_DRAWS" ]; then args+=(--draws); for s in $DRAW_LIST; do args+=("$s"); done; fi
"$PY" -I "$QKV_DIR/qkv_analysis.py" --results "$OUT_ROOT" --s1 "$S1_RESULTS" --s1-code "$H100_DIR/analyze_s1.py" \
  --x6-code "$REV_DIR/x6_analysis.py" "${args[@]}" > /dev/null 2>> "$PROG" \
  || log "qkv_analysis.py failed (see progress.log); the data are not affected"
if [ ${#failed[@]} -eq 0 ]; then
  echo "complete $(date -Is)" > "$OUT_ROOT/done"
  log "QKV complete; registered analysis in $OUT_ROOT/qkv_analysis.txt"
else
  log "QKV not complete: ${failed[*]}; run the same command again to resume"
  exit 1
fi
