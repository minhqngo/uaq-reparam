#!/usr/bin/env bash
# R5's exactness check (r5_check.py) at s = 2: three actor updates on a fixed batch in VeRL's FSDP2 engine for R4 (UAQ
# checkpoint, plain settings), an R4 repeat, R5 (Theorem 2(b)-(c) settings) and R5o (R5 with ordinary clipping).
# Expected: the R4 repeat and R5 bit-identical to R4 (2 lines BIT-IDENTICAL), R5o different (1 line DIFFERENT).
#   bash experiments/common/r5_check.sh gsm8k              S3's check: Qwen2.5-0.5B-Instruct on one GPU
#   [NGPU=8] bash experiments/common/r5_check.sh dapo <1.5b|7b>   S4's gate G3: all GPUs under torchrun
# Needs the GPUs to itself (0.5B and 1.5B: minutes; 7B: about half an hour). Writes OUT (default
# experiments/s3/results/r5_check, or experiments/s4/results/gates/r5_check_<size>): {R4,R4r,R5,R5o}/, their logs,
# compare.txt, and PASS or FAIL. A missing s = 2 UAQ checkpoint is made first (python -m qurl.uaq, on the CPU).
set -euo pipefail
BATCH=$1
COMMON=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$COMMON/env.sh"
case "$BATCH" in
  gsm8k)
    BASE=Qwen/Qwen2.5-0.5B-Instruct; M2="$MODELS/qwen0.5b-instruct-uaq2"
    OUT=${OUT:-$QURL_EXP/s3/results/r5_check}
    LAUNCH=("$PY_VERL")
    EXTRA=(--tokenizer "$BASE" --data "$DATA_ROOT/gsm8k/train.parquet") ;;   # S3's tokenizer: the base model's
  dapo)
    SIZE=${2:?size: 1.5b or 7b}
    case "$SIZE" in
      7b)   BASE=Qwen/Qwen2.5-Math-7B;   M2="$MODELS/qwen2.5-math-7b-uaq2" ;;
      1.5b) BASE=Qwen/Qwen2.5-Math-1.5B; M2="$MODELS/qwen2.5-math-1.5b-uaq2" ;;
      *) echo "size must be 1.5b or 7b" >&2; exit 1 ;;
    esac
    OUT=${OUT:-$QURL_EXP/s4/results/gates/r5_check_$SIZE}
    LAUNCH=("$VENVS/verl/bin/torchrun" --standalone --nproc_per_node "${NGPU:-8}")
    EXTRA=(--data "$DATA_ROOT/s4/dapo17k.parquet") ;;
  *) echo "usage: r5_check.sh gsm8k | r5_check.sh dapo <1.5b|7b>" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
rm -f "$OUT/PASS" "$OUT/FAIL"
if [ ! -f "$M2/uaq.json" ]; then
  CUDA_VISIBLE_DEVICES='' "$PY_VERL" -m qurl.uaq --model "$BASE" --s 2 --out "$M2"      # on the CPU, a minute or more
fi
for arm in R4 R4r R5 R5o; do
  case $arm in
    R4|R4r) A=R4; M=$M2 ;;
    *) A=$arm; M=$BASE ;;
  esac
  "${LAUNCH[@]}" "$COMMON/r5_check.py" run --batch "$BATCH" --arm "$A" --model "$M" --out "$OUT/$arm" "${EXTRA[@]}" \
    > "$OUT/$arm.log" 2>&1 || { echo "$arm failed; see $OUT/$arm.log" >&2; touch "$OUT/FAIL"; exit 1; }
  grep -h "grad norms (before" "$OUT/$arm.log" | sed "s/^/$arm: /"
done
for other in R4r R5 R5o; do "$PY_VERL" "$COMMON/r5_check.py" compare "$OUT/R4" "$OUT/$other"; echo; done \
  | tee "$OUT/compare.txt"
if [ "$(grep -c "BIT-IDENTICAL" "$OUT/compare.txt")" = 2 ] && [ "$(grep -c "  DIFFERENT" "$OUT/compare.txt")" = 1 ]; then
  touch "$OUT/PASS"; echo "R5 exactness ($BATCH${SIZE:+ $SIZE}): PASS"
else
  touch "$OUT/FAIL"; echo "R5 exactness ($BATCH${SIZE:+ $SIZE}): FAIL"; exit 1
fi
