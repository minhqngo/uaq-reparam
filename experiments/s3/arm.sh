#!/usr/bin/env bash
# S3's UAQ experiment: arms R1-R6 on QuRL's GSM8K setup, through pilot.sh.
#   [QURL_S=1.5] [BASE_LR=1e-6] bash experiments/s3/arm.sh <arm> <tag> [steps] [extra Hydra overrides ...]
#   e.g. bash experiments/s3/arm.sh R5 r5_s1 435 trainer.test_freq=29 data.seed=1
# Every arm trains the actor with FSDP2 and qurl.verl's optimizer path (QURL_OPT), so the arms run identical code
# and differ only in what the arm changes (common/verl.sh, qurl_arm):
#   R1  BF16 rollout
#   R2  BF16 rollout, UAQ checkpoint (W_QKV/s, gamma*s; python -m qurl.uaq)
#   R3  QuRL: INT8 W8A8 rollout re-quantized at every sync, token-level TIS (C = QURL_TIS_C, default 2), ACR
#   R4  R3 with the UAQ checkpoint
#   R5  R3 without UAQ, with Theorem 2(b)-(c)'s per-group optimizer settings and clipping rule (c) for s
#   R6  R3 with the global learning rate x s (the paper's control)
# s = QURL_S (default 1.5, the paper's). The base actor learning rate is BASE_LR (default 1e-6); R6 uses s*BASE_LR,
# so change it through BASE_LR, not through an lr override. The UAQ checkpoint is UAQ_MODEL (default
# $MODELS/qwen0.5b-instruct-uaq<s>).
# pilot.sh's own ARM=R1/R3 runs (the Table 1 check) use VeRL's default optimizer and FSDP1 instead.
set -euo pipefail
ARM=$1; TAG=$2; shift 2
STEPS=${1:-10}; [ $# -gt 0 ] && shift
S3=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$S3/../common/env.sh"
. "$S3/../common/verl.sh"
export QURL_S=${QURL_S:-1.5}
BASE_LR=${BASE_LR:-1e-6}
BASE=Qwen/Qwen2.5-0.5B-Instruct
UAQ_MODEL=${UAQ_MODEL:-$MODELS/qwen0.5b-instruct-uaq$QURL_S}

qurl_arm "$ARM" "$BASE" "$UAQ_MODEL" "$BASE_LR"
EXTRA=(actor_rollout_ref.model.external_lib=qurl.verl actor_rollout_ref.actor.strategy=fsdp2
       actor_rollout_ref.actor.optim.lr="$BASE_LR")
[ "$ARM_MODEL" = "$BASE" ] || EXTRA+=(actor_rollout_ref.model.path="$ARM_MODEL")
[ "$ARM_LR" = "$BASE_LR" ] || EXTRA+=(actor_rollout_ref.actor.optim.lr="$ARM_LR")   # R6: Hydra keeps the last value
[ "$ARM_INT8" = 1 ] && ROLLOUT=R3 || ROLLOUT=R1

mkdir -p "$S3/results/$TAG"
{
  echo "arm $ARM (rollout: pilot.sh ARM=$ROLLOUT) | QURL_OPT=$QURL_OPT | QURL_S=$QURL_S | BASE_LR=$BASE_LR"
  [ "$ARM" = R2 ] || [ "$ARM" = R4 ] && cat "$UAQ_MODEL/uaq.json"
  printf 'arm overrides: %s\n' "${EXTRA[*]}"
} > "$S3/results/$TAG/arm.txt" || true
ARM=$ROLLOUT bash "$S3/pilot.sh" "$TAG" "$STEPS" "${EXTRA[@]}" "$@"
