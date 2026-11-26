# shellcheck shell=bash
# Helpers shared by the experiment queues and drivers. Source it after env.sh.

log() { echo "[$(date -Is)] $*"; }

# run <command ...>: runs the command, or only prints it with DRY_RUN=1.
run() { if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY RUN: $*"; else "$@"; fi; }

# gpu_busy [pgrep pattern ...]: true while a process matching a pattern runs or the GPU has a compute process.
gpu_busy() {
  local p
  for p in "$@"; do pgrep -f "$p" > /dev/null && return 0; done
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .
}

# wait_gpu <message> [pgrep pattern ...]: blocks until gpu_busy is false, polling every minute (WAIT_POLL seconds);
# logs "waiting <message>" once.
wait_gpu() {
  local msg=$1 waited=0
  shift
  while gpu_busy "$@"; do
    [ $waited = 1 ] || log "waiting $msg"
    waited=1
    sleep "${WAIT_POLL:-60}"
  done
}

# run_status <results dir> <tag>: done (summary.txt written), incomplete (a folder without it) or pending.
run_status() {
  if [ -s "$1/$2/summary.txt" ]; then echo "done"
  elif [ -d "$1/$2" ]; then echo incomplete
  else echo pending; fi
}

# move_aside <results dir> <tag>: an unfinished run's folder becomes <tag>.incomplete.<unix time>.
move_aside() {
  local aside
  aside="$1/$2.incomplete.$(date +%s)"
  log "moving the unfinished $2 aside to $(basename "$aside")"
  run mv "$1/$2" "$aside"
}

# score_s1 <python> <log file> <model> <responses> <out json> [e0_logprobs.py score options]
# S1's teacher-forced scoring (e0/e0_logprobs.py score), skipped if <out json> exists, so a re-run resumes. The scorer
# writes its JSON atomically before vLLM shuts down, so a non-zero exit with a complete JSON (vLLM aborting at
# interpreter exit) counts as success. (X6 and X7 score with two tries and their own progress lines.)
score_s1() {
  local py=$1 logf=$2 out=$5
  shift 2
  if [ -s "$out" ]; then echo "skip $out (exists)" >> "$logf"; return 0; fi
  "$py" "$QURL_EXP/e0/e0_logprobs.py" score "$@" >> "$logf" 2>&1 || [ -s "$out" ]
}

# complete_ckpt <dir>: a Hugging Face checkpoint folder with its config and weights.
complete_ckpt() { [ -f "$1/config.json" ] && compgen -G "$1/*.safetensors" > /dev/null; }
