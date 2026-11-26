# shellcheck shell=bash
# VeRL launch pieces shared by S3 (s3/arm.sh, s3/pilot.sh) and S4 (s4/run.sh). Source it after env.sh.

# qurl_arm <arm> <base model> <UAQ checkpoint> <base learning rate>
# The arms of the UAQ experiment (Theorem 2):
#   R1  BF16 rollout                 R2  R1 with the UAQ checkpoint (W_QKV / s, input-layernorm gain * s)
#   R3  QuRL's INT8 rollout          R4  R3 with the UAQ checkpoint
#   R5  R3 without UAQ, with Theorem 2(b)-(c)'s per-group optimizer settings and clipping rule (c) for s
#   R6  R3 with the global learning rate x s (QuRL's control)
# with s = QURL_S. Sets QURL_OPT (exported: r5 for R5, plain otherwise, so that every arm runs qurl.verl's optimizer
# path), ARM_MODEL (the UAQ checkpoint for R2 and R4), ARM_LR (s x the base rate for R6) and ARM_INT8 (1 for R3-R6).
qurl_arm() {
  local arm=$1 base=$2 uaq=$3 lr=$4
  export QURL_OPT=plain
  ARM_MODEL=$base
  ARM_LR=$lr
  case "$arm" in
    R1|R3) ;;
    R2|R4)
      [ -f "$uaq/uaq.json" ] || {
        echo "no UAQ checkpoint at $uaq: $PY_VERL -m qurl.uaq --model $base --s $QURL_S --out $uaq" >&2; return 1; }
      ARM_MODEL=$uaq ;;
    R5) export QURL_OPT=r5 ;;
    R6) ARM_LR=$("$PY_VERL" -c "print(float('$QURL_S') * float('$lr'))") ;;
    *) echo "unknown arm $arm (R1-R6)" >&2; return 1 ;;
  esac
  case "$arm" in R1|R2) ARM_INT8=0 ;; *) ARM_INT8=1 ;; esac
}

# int8_overrides [max_position_embeddings]
# Sets INT8_ARGS, the Hydra overrides of QuRL's INT8 arms:
#  - QuRL's objective: TIS weight min(rho, C) and ACR's upper bound, applied by the qurl_acr loss
#    (qurl.verl.acr, C = QURL_TIS_C), which needs VeRL's token-level rho = pi_old / mu untruncated (hence the huge
#    threshold);
#  - the INT8 W8A8 rollout: vLLM builds compressed-tensors INT8 layers (S1's quantizer config,
#    qurl/int8_w8a8_config.json), and qurl.verl's worker extension re-quantizes the synced weights into them at every
#    weight sync. vLLM's hf_overrides replaces VeRL's own, so it also carries a raised context length when given.
# The training workers must also load qurl.verl (actor_rollout_ref.model.external_lib=qurl.verl).
int8_overrides() {
  local hf
  hf=$("$PY_VERL" -m qurl.int8_w8a8 hf-overrides ${1:+--max-pos "$1"})
  INT8_ARGS=(
    actor_rollout_ref.actor.policy_loss.loss_mode=qurl_acr
    algorithm.rollout_correction.rollout_is=token
    algorithm.rollout_correction.rollout_is_threshold=1e30
    +actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=compressed-tensors
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides='${hf}'"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=qurl.verl.int8_rollout.QuRLWorkerExtension
  )
}

# record_code <file>: appends the md5 sums of the qurl package's files, so every run records the code it ran.
record_code() {
  ( cd "$QURL_SRC" && md5sum qurl/*.py qurl/*.json qurl/verl/*.py ) | sed 's/^/code: /' >> "$1"
}
