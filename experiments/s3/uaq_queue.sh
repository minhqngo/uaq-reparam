#!/usr/bin/env bash
# S3's UAQ experiment: the runs of arm.sh at actor lr 1e-6, 435 steps each, back to back.
#   nohup bash experiments/s3/uaq_queue.sh [--plan main|seeds45] > uaq_queue.log 2>&1 < /dev/null &   # start, resume
#   bash experiments/s3/uaq_queue.sh [--plan ...] --list        # plan and status
#   bash experiments/s3/uaq_queue.sh [--plan ...] --progress    # progress of every run (progress.sh)
# Plans:
#   main     the 18 runs: R3, R4, R5 for seeds 1-3 (H1, 9 runs) first, then R1, R2, R6 for seeds 1-3 (H2, H3)
#   seeds45  R4 and R5 for seeds 4 and 5 (H1's added seeds, decided 2026-11-11); waits for the main queue and starts
#            only once all its runs finished (FORCE=1 skips that check)
# What it does, in order:
#   1. Waits until no other pilot.sh (and, for seeds45, no main queue) is running and the GPU has no compute process.
#   2. Prerequisites: the s = 1.5 UAQ checkpoint for R2/R4 (written on the CPU if missing), and R5's exactness check on
#      this GPU (common/r5_check.sh gsm8k). The queue stops unless R5 and the R4 repeat are bit-identical to R4.
#   3. The runs. Seed k sets data.seed=k (prompt order) and actor_rollout_ref.rollout.seed=42+k (sampling); the arms of a
#      seed share both, so arm-to-arm comparisons are paired by prompt order. Validation every epoch (29 steps).
# Resumable: a finished run (summary.txt present) is skipped; an unfinished run's folder is moved aside to
# <tag>.incomplete.<unix time> and the run starts over. The queue stops at the first failed run (set
# CONTINUE_ON_FAIL=1 to go on instead), so a systematic problem does not burn through the remaining runs.
# Environment: STEPS (default 435), QURL_S (default 1.5), BASE_LR (default 1e-6), DRY_RUN=1 (print, do not run).
set -uo pipefail
S3=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$S3/../common/env.sh"
. "$S3/../common/lib.sh"
RESULTS="$S3/results"
STEPS=${STEPS:-435}
export QURL_S=${QURL_S:-1.5}
export BASE_LR=${BASE_LR:-1e-6}
UAQ_MODEL="$MODELS/qwen0.5b-instruct-uaq$QURL_S"
PLAN=main
if [ "${1:-}" = --plan ]; then PLAN=${2:?--plan main|seeds45}; shift 2; fi

plan() {   # "arm seed tag" lines in run order
  case "$1" in
    main)
      for group in "R3 R4 R5" "R1 R2 R6"; do
        for seed in 1 2 3; do
          for arm in $group; do echo "$arm $seed uaq_${arm}_s${seed}"; done
        done
      done ;;
    seeds45)   # each seed's pair runs back to back
      for seed in 4 5; do
        for arm in R4 R5; do echo "$arm $seed uaq_${arm}_s${seed}"; done
      done ;;
    *) echo "unknown plan $1 (main, seeds45)" >&2; return 2 ;;
  esac
}
plan "$PLAN" > /dev/null || exit 2

case "${1:-}" in
  --tags) plan "$PLAN" | awk '{print $3}' | tr '\n' ' '; echo; exit 0 ;;
  --list) plan "$PLAN" | while read -r arm seed tag; do
            printf '%-4s seed %s  %-14s %s\n' "$arm" "$seed" "$tag" "$(run_status "$RESULTS" "$tag")"; done; exit 0 ;;
  --progress) mapfile -t tags < <(plan "$PLAN" | awk '{print $3}'); bash "$S3/progress.sh" "${tags[@]}"; exit 0 ;;
  "") ;;
  *) echo "usage: uaq_queue.sh [--plan main|seeds45] [--list|--tags|--progress]" >&2; exit 2 ;;
esac

log "UAQ queue ($PLAN): $(plan "$PLAN" | wc -l) runs, $STEPS steps each, s = $QURL_S, base lr $BASE_LR"
md5sum "$S3"/uaq_queue.sh "$S3"/pilot.sh "$S3"/arm.sh 2>/dev/null | sed 's/^/  code: /'

# 1. Wait for the GPU (and, for seeds 4-5, for the main queue: the pattern matches only a bash process running this
#    script without --plan seeds45).
if [ "$PLAN" = seeds45 ]; then
  wait_gpu "for the main queue to finish and the GPU to be free" \
    '^([^ ]*/)?bash [^ ]*uaq_queue\.sh( --plan main)?( |$)' '[p]ilot\.sh'
else
  wait_gpu "for the GPU (another pilot.sh or GPU process is running)" '[p]ilot\.sh'
fi
log "GPU free"

# 2. Prerequisites.
if [ "$PLAN" = seeds45 ] && [ "${FORCE:-0}" != 1 ]; then
  missing=""
  for t in $(plan main | awk '{print $3}'); do
    [ -s "$RESULTS/$t/summary.txt" ] || missing="$missing $t"
  done
  if [ -n "$missing" ]; then
    log "the main queue did not finish all its runs; missing:$missing. Not starting (FORCE=1 starts anyway)."
    exit 1
  fi
  log "all $(plan main | wc -l) runs of the main queue finished"
fi
if [ ! -f "$UAQ_MODEL/uaq.json" ]; then
  log "writing the UAQ checkpoint at $UAQ_MODEL"
  run env CUDA_VISIBLE_DEVICES='' "$PY_VERL" -m qurl.uaq --model Qwen/Qwen2.5-0.5B-Instruct --s "$QURL_S" \
    --out "$UAQ_MODEL" || { log "UAQ checkpoint failed"; exit 1; }
fi
if [ ! -s "$RESULTS/r5_check/compare.txt" ]; then
  log "running R5's exactness check (common/r5_check.sh gsm8k)"
  run bash "$QURL_EXP/common/r5_check.sh" gsm8k || { log "r5_check.sh failed"; exit 1; }
fi
if [ "${DRY_RUN:-0}" != 1 ]; then
  n_ok=$(grep -c "BIT-IDENTICAL" "$RESULTS/r5_check/compare.txt" || true)
  if [ "${n_ok:-0}" -lt 2 ]; then
    log "R5's exactness check did not pass (expected R4 repeat and R5 bit-identical to R4); see results/r5_check/compare.txt"
    exit 1
  fi
  log "R5's exactness check passed"
fi

# 3. The runs.
plan "$PLAN" | while read -r arm seed tag; do
  st=$(run_status "$RESULTS" "$tag")
  if [ "$st" = "done" ]; then log "skip $tag (done)"; continue; fi
  [ "$st" = incomplete ] && move_aside "$RESULTS" "$tag"
  log "start $tag (arm $arm, seed $seed)"
  run bash "$S3/arm.sh" "$arm" "$tag" "$STEPS" trainer.test_freq=29 data.seed="$seed" \
    actor_rollout_ref.rollout.seed=$((42 + seed)) < /dev/null
  rc=$?
  log "end $tag: exit $rc"
  if [ $rc -ne 0 ] && [ "${CONTINUE_ON_FAIL:-0}" != 1 ]; then
    log "stopping the queue after a failed run; fix it and start the queue again (finished runs are skipped)"
    exit 1
  fi
done || exit 1
log "UAQ queue ($PLAN) finished"
mapfile -t tags < <(plan "$PLAN" | awk '{print $3}')
bash "$S3/progress.sh" "${tags[@]}"
