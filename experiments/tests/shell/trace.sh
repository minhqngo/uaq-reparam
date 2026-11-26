#!/usr/bin/env bash
# Launch traces: the as-run scripts (tag as-run-2026-11-25, deployed in their server layout ~/qurl/<exp>) and the
# consolidated scripts (this checkout) run the same scenarios with a stand-in Python, torchrun and nvidia-smi under a
# throwaway HOME. For each scenario the trace holds every interpreter call (the full VeRL command line included), the
# environment VeRL's trainer would start with, and the run's env.txt / arm.txt. Paths, dates and md5 sums are
# normalized; the diff between the two traces must equal the reviewed expected/<scenario>.diff.
#   bash experiments/tests/shell/trace.sh [scenario ...]     (all scenarios by default; needs bash, python, and git unless as_run/ is present)
#   UPDATE=1 bash experiments/tests/shell/trace.sh ...        rewrite the expected diffs (review them before committing)
#   KEEP_TRACES=<dir> bash experiments/tests/shell/trace.sh   also keep both normalized traces of each scenario
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
TAG=${AS_RUN_TAG:-as-run-2026-11-25}
AS_RUN_DIR=${AS_RUN_DIR:-$REPO/as_run}   # used instead of the tag when it holds the as-run tree (the code release)
REAL_PY=${REAL_PY:-$(command -v python3 || command -v python)}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export REAL_PY

setup_home() {   # <home> <old|new>
  local home=$1 tree=$2
  mkdir -p "$home/bin" "$home/data/gsm8k" "$home/data/s4"
  for v in verl qurl llmc; do
    mkdir -p "$home/venvs/$v/bin"
    cp "$HERE/fake_python" "$home/venvs/$v/bin/python"
    printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "$home/venvs/$v/bin/python" > "$home/venvs/$v/bin/torchrun"
    chmod +x "$home/venvs/$v/bin/python" "$home/venvs/$v/bin/torchrun"
  done
  printf '#!/usr/bin/env bash\ncase "$*" in *compute-apps*) ;; *) echo "FAKE-GPU, 0, 0 MiB";; esac\n' > "$home/bin/nvidia-smi"
  chmod +x "$home/bin/nvidia-smi"
  # For the queue, S1, S2 and revision scenarios: no waiting, no other job running, a fixed amount of free disk.
  mkdir -p "$home/shim"
  printf '#!/usr/bin/env bash\nexit 0\n' > "$home/shim/sleep"
  printf '#!/usr/bin/env bash\nexit 1\n' > "$home/shim/pgrep"
  printf '%s\n' '#!/usr/bin/env bash' 'case "$*" in' \
    "  *--output=avail*) printf 'Avail\\n 900G\\n' ;;" \
    "  *) printf 'Filesystem 1K-blocks Used Available Use%% Mounted on\\nfake 1000000000 100000000 900000000 10%% /\\n' ;;" \
    'esac' > "$home/shim/df"
  chmod +x "$home/shim/sleep" "$home/shim/pgrep" "$home/shim/df"
  for m in qwen0.5b-instruct-uaq1.5 qwen0.5b-instruct-uaq2 qwen2.5-math-1.5b-uaq1.5 qwen2.5-math-7b-uaq1.5 \
           qwen2.5-math-1.5b-uaq2 qwen2.5-math-7b-uaq2; do
    mkdir -p "$home/qurl/models/$m"; echo '{"fake": true}' > "$home/qurl/models/$m/uaq.json"
  done
  if [ "$tree" = old ]; then   # the as-run scripts, in the server layout they ran in
    mkdir -p "$home/qurl"
    if [ -d "$AS_RUN_DIR/experiments" ]; then   # a copy without git history ships the as-run files instead of the tag
      cp -r "$AS_RUN_DIR/experiments" "$WORK/$tree-src/"
    else
      git -C "$REPO" archive "$TAG" experiments | tar -x -C "$WORK/$tree-src"
    fi
    for d in "$WORK/$tree-src/experiments"/*/; do
      n=$(basename "$d"); rm -rf "$d/results" "$d/rental" "$d/copies" "$d/shakeout"; cp -r "$d" "$home/qurl/$n"
    done
  else                         # this checkout, without its results
    mkdir -p "$home/release"
    tar -C "$REPO" --exclude='*/results' --exclude='*/rental' --exclude='*/copies' --exclude='*/shakeout' \
        --exclude='__pycache__' -cf - experiments qurl/src | tar -x -C "$home/release"
  fi
}

s1_inputs() {   # <experiments dir> <home>: S1's responses, and some of its checkpoints, as the later jobs find them
  local X=$1 home=$2 t v
  for t in qwen0.5b-instruct math1.5b math7b t1; do
    mkdir -p "$X/h100/results/$t"; echo '{"fake": "responses"}' > "$X/h100/results/$t/responses.json"
  done
  for v in qwen0.5b-instruct/uaq_s2 qwen0.5b-instruct/uaq_s1.5 qwen0.5b-instruct/int8_w8a8_orig \
           qwen0.5b-instruct/int8_w8a8_s2 qwen0.5b-instruct/int8_w8a8_s1.5 math1.5b/uaq_s1.5 math1.5b/int8_w8a8_orig \
           t1/uaq_s2; do
    mkdir -p "$home/e0_work/$v"; echo '{}' > "$home/e0_work/$v/config.json"; echo fake > "$home/e0_work/$v/model.safetensors"
  done
}

run_scenario() {   # <old|new> <scenario>
  local tree=$1 sc=$2 home="$WORK/$1-home" log="$WORK/$1-$2.trace"
  local X shim="" fake_out=0
  if [ "$tree" = old ]; then X="$home/qurl"; else X="$home/release/experiments"; fi
  case "$sc" in s1_*|s2_*|x[0-9]_*|rev_*) shim="$home/shim:"; fake_out=1 ;; q_*) shim="$home/shim:" ;; esac
  : > "$log"
  (
    export HOME="$home" PATH="$shim$home/bin:$PATH" TRACE_LOG="$log" FAKE_OUT_DIRS=$fake_out
    unset PYTHONPATH QURL_OPT QURL_S QURL_REFIT_S3_COMPAT QURL_CLIP_NORM QURL_TIS_C QURL_E3_PATH QURL_INT8_DUMP_DIR \
          VENVS DATA_ROOT MODELS QURL_EXP QURL_SRC S1_WORK
    cd "$home"
    case "$sc" in
      s3_pilot_R1)  bash "$X/s3/pilot.sh" t1 10 ;;
      s3_pilot_R3)  ARM=R3 bash "$X/s3/pilot.sh" t1 10 ;;
      s3_arm_R[1-6]) bash "$X/s3/arm.sh" "${sc#s3_arm_}" t1 435 trainer.test_freq=29 data.seed=1 ;;
      s4_run_7b_R[1-6]) NO_FINISH=1 bash "$X/s4/run.sh" 7b "${sc#s4_run_7b_}" t1 200 ;;
      s4_run_1.5b_R4) NO_FINISH=1 DUMP=1 bash "$X/s4/run.sh" 1.5b R4 t1 25 ;;
      e2_run)       bash "$X/e2/e2_run.sh" t1 3 ;;
      # queues: their listings and a dry run (DRY_RUN=1 prints every command instead of running it)
      q_s3_list)    bash "$X/s3/uaq_queue.sh" --list; bash "$X/s3/uaq_queue.sh" --tags ;;
      q_s3_dry)     DRY_RUN=1 WAIT_POLL=0 bash "$X/s3/uaq_queue.sh" ;;
      q_s3_seeds45_list)
        if [ "$tree" = old ]; then bash "$X/s3/uaq_seeds45.sh" --list; bash "$X/s3/uaq_seeds45.sh" --tags
        else bash "$X/s3/uaq_queue.sh" --plan seeds45 --list; bash "$X/s3/uaq_queue.sh" --plan seeds45 --tags; fi ;;
      q_s3_seeds45_dry)
        mkdir -p "$X/s3/results/r5_check"; printf '  BIT-IDENTICAL\n  BIT-IDENTICAL\n  DIFFERENT\n' > "$X/s3/results/r5_check/compare.txt"
        if [ "$tree" = old ]; then DRY_RUN=1 FORCE=1 bash "$X/s3/uaq_seeds45.sh"
        else DRY_RUN=1 FORCE=1 WAIT_POLL=0 bash "$X/s3/uaq_queue.sh" --plan seeds45; fi
        rm -rf "$X/s3/results/r5_check" ;;
      # S1, S2 and the revision jobs: every command and every file they write (results/), stdout included
      s1_run)       bash "$X/h100/s1_run.sh" Qwen/Qwen2.5-0.5B-Instruct t1 fp8_per_tensor ;;
      s1_repeat_fp8) s1_inputs "$X" "$home"; bash "$X/h100/repeat_fp8.sh" Qwen/Qwen2.5-0.5B-Instruct t1 ;;
      s2_run)       bash "$X/s2/s2_run.sh" t1 --lr 1e-6 ;;
      x1_run)       bash "$X/rev/x1_base.sh" ;;
      x2_run)       mkdir -p "$X/e2/results/r/dumps/full"
                    touch "$X/e2/results/r/dumps/full/sync0001_b0.pt" "$X/e2/results/r/dumps/full/sync0436_b0.pt"
                    bash "$X/rev/x2_e2dumps.sh" ;;
      x3_run)       bash "$X/rev/x3_run.sh" R3 1 ;;
      x4_run)       bash "$X/rev/x4_run.sh" ;;
      x5_run)       bash "$X/rev/x5_run.sh" R5 6 ;;
      x6_run)       s1_inputs "$X" "$home"
                    X6_MODELS="Qwen/Qwen2.5-Math-1.5B=math1.5b" X6_DRAWS="1.45 1.55" bash "$X/rev/x6_run.sh" ;;
      x7_run)       s1_inputs "$X" "$home"; bash "$X/rev/x7_run.sh" ;;
      rev_preflight) s1_inputs "$X" "$home"; bash "$X/rev/preflight.sh" ;;
      q_rev_list)   bash "$X/rev/queue.sh" --list ;;
      q_s4_list)    bash "$X/s4/queue.sh" --list ;;
      # S4's queue decisions on a simulated clock (110.5 h, so that no plan ends exactly at the limit)
      q_s4_dry)     FORCE=1 DRY_RUN=1 END="now + 6630 minutes" HOURS_7B=28 HOURS_1_5B=11 HOURS_7B_M=4 HOURS_1_5B_M=2 \
                      bash "$X/s4/queue.sh" ;;
      *) echo "unknown scenario $sc" >&2; exit 2 ;;
    esac
  ) > "$WORK/$tree-$sc.out" 2>&1 || echo "EXIT $?" >> "$log"
  case "$sc" in q_*|s1_*|s2_*|x[0-9]_*|rev_*) { echo "== stdout"; cat "$WORK/$tree-$sc.out"; } >> "$log" ;; esac
  if [ "$fake_out" = 1 ]; then
    (cd "$X" && find . -path './*/results/*' -type f | LC_ALL=C sort) | while read -r f; do
      { echo "== file $f"; cat "$X/$f"; } >> "$log"
    done
    rm -rf "$X"/*/results "$X/rev/tmp" "$X/rev/ckpt" "$home/e0_work" "$home/hf"
  fi
  for f in $(cd "$X" && ls -d */results/t1 2>/dev/null); do
    for g in env.txt arm.txt e2_run.txt; do
      [ -f "$X/$f/$g" ] && { echo "== $g"; cat "$X/$f/$g"; } >> "$log"
    done
  done
  rm -rf "$X"/*/results/t1 "$X"/*/ckpt
  # normalize: tree locations, the HOME, dates and epoch stamps, md5 sums, free disk space
  sed -E -e "s#$home/release/experiments#<EXP>#g; s#$home/release/qurl/src#<QURL_SRC>#g; s#$home/qurl/(s2|s3|s4|e0|e2|h100|rev|qkv)#<EXP>/\\1#g" \
         -e "s#$home#~#g" \
         -e 's/[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}[+-][0-9:]{5}/<DATE>/g' \
         -e 's/(\.incomplete\.)[0-9]{9,}/\1<EPOCH>/g' \
         -e 's/(attempt |QURL_RUN_ATTEMPT=)[0-9]{9,}/\1<EPOCH>/g' \
         -e '/(^| )code: /d' \
         -e 's/(disk: need about [0-9]+ GB, )[0-9]+( GB available)/\1<N>\2/' \
         -e 's/(finished in |elapsed )[0-9]+ min/\1<N> min/g' \
         -e '/^PY -c /s/\b1[0-9]{9}\b/<T>/g' \
         -e 's/(would end )[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}/\1<T>/' \
         "$log" > "$log.norm"
}

SCENARIOS=(s3_pilot_R1 s3_pilot_R3 s3_arm_R1 s3_arm_R2 s3_arm_R3 s3_arm_R4 s3_arm_R5 s3_arm_R6
           s4_run_7b_R1 s4_run_7b_R3 s4_run_7b_R4 s4_run_7b_R5 s4_run_7b_R6 s4_run_1.5b_R4 e2_run
           q_s3_list q_s3_dry q_s3_seeds45_list q_s3_seeds45_dry
           s1_run s1_repeat_fp8 s2_run x1_run x2_run x3_run x4_run x5_run x6_run x7_run rev_preflight q_rev_list
           q_s4_list q_s4_dry)
[ $# -gt 0 ] && SCENARIOS=("$@")
mkdir -p "$WORK/old-src" "$HERE/expected"
setup_home "$WORK/old-home" old
setup_home "$WORK/new-home" new
fail=0
for sc in "${SCENARIOS[@]}"; do
  run_scenario old "$sc"
  run_scenario new "$sc"
  diff -u --label "as-run/$sc" --label "new/$sc" "$WORK/old-$sc.trace.norm" "$WORK/new-$sc.trace.norm" \
    > "$WORK/$sc.diff" || true
  if [ -n "${KEEP_TRACES:-}" ]; then   # keep both normalized traces for reading
    mkdir -p "$KEEP_TRACES"; cp "$WORK/old-$sc.trace.norm" "$WORK/new-$sc.trace.norm" "$KEEP_TRACES/"
  fi
  if [ -n "${UPDATE:-}" ]; then
    cp "$WORK/$sc.diff" "$HERE/expected/$sc.diff"; echo "updated expected/$sc.diff"
  elif ! cmp -s "$WORK/$sc.diff" "$HERE/expected/$sc.diff"; then
    echo "FAIL $sc: the trace diff differs from expected/$sc.diff"
    { diff "$HERE/expected/$sc.diff" "$WORK/$sc.diff" | head -40; } || true
    fail=1
  else
    echo "ok   $sc"
  fi
done
exit $fail
