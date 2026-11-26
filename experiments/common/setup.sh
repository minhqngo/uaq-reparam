#!/usr/bin/env bash
# Environment setup for the experiments, all in user space (no root, docker or nvcc needed, except where noted).
# Every step is idempotent: re-running skips what is done.
#   bash experiments/common/setup.sh venvs
#       uv (into ~/.local/bin), $VENVS/qurl (uv-managed Python 3.12 + vLLM 0.33.0, prebuilt wheels: S1, S2, X4, X6,
#       QKV) and $VENVS/llmc (llm-compressor 0.15.0, only to write S1's INT8 W8A8 checkpoints); VLLM_VERSION and
#       LLMC_VERSION override the pins
#   bash experiments/common/setup.sh verl [--critic-patch] [--nccl-no-ib] [--flash-attn build|skip]
#       VeRL v0.9.1 (source in VERL_SRC, default ~/qurl/verl, installed editable) in ~/venvs/verl with uv.lock's
#       "vllm + fsdp" stack: vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.9.0. flash-attn is left out of the lock
#       install: v0.9.1's lock points at a wheelhouse release that has since been removed.
#         --critic-patch      S3: v0.9.1's critic loader hard-codes flash-attention; patch it to use the configured
#                             attention (S3 trains with SDPA). GRPO (S4) has no critic and does not need it.
#         --nccl-no-ib        S4's rental node: NCCL's InfiniBand/RoCE transport off (~/.nccl.conf); on that node it
#                             picked an Intel RoCE NIC and segfaulted at the first collective. One node talks over NVLink.
#         --flash-attn build  S4: build flash-attn 2.8.3 for SM90 from source (needs nvcc 13.x; 30-60 min); else SDPA.
#   bash experiments/common/setup.sh gsm8k
#       S3, E2, X1-X5: VeRL's GSM8K preprocessing into $DATA_ROOT/gsm8k and Qwen2.5-0.5B-Instruct's weights; records
#       the stack in experiments/s3/env.txt
#   [SIZES="1.5b 7b"] bash experiments/common/setup.sh s4
#       S4 (after `verl --nccl-no-ib --flash-attn build` on the node): check_node.py on every GPU, the Qwen2.5-Math
#       weights, their FP32 UAQ checkpoints at s = 1.5 and 2 (python -m qurl.uaq, on the CPU; 30 GB each for 7B), the
#       data (prepare_data.py: DAPO-Math-17k, AIME 2024, MATH-500); records the stack in experiments/s4/env.txt
# The 8-GPU node itself (driver, Fabric Manager, CUDA 13.0 toolkit) is prepared by experiments/s4/bootstrap_node.sh,
# which needs root.
set -euo pipefail
COMMON=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$COMMON/env.sh"
export PATH="$HOME/.local/bin:$PATH"
VERL_TAG=v0.9.1
VERL_SRC=${VERL_SRC:-$HOME/qurl/verl}
VENV_VERL="$VENVS/verl"

need_uv() {
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  uv --version
}

setup_venvs() {
  need_uv
  # The versions the experiments ran (recorded in their manifests): vLLM 0.33.0 with torch 2.14.0+cu132, and
  # llm-compressor 0.15.0 with compressed-tensors 0.20.1.
  [ -x "$VENVS/qurl/bin/python" ] || uv venv --managed-python --python 3.12 "$VENVS/qurl"
  VIRTUAL_ENV="$VENVS/qurl" uv pip install --python "$VENVS/qurl/bin/python" "vllm==${VLLM_VERSION:-0.33.0}" \
    --torch-backend=auto
  [ -x "$VENVS/llmc/bin/python" ] || uv venv --managed-python --python 3.12 "$VENVS/llmc"
  uv pip install --python "$VENVS/llmc/bin/python" "llmcompressor==${LLMC_VERSION:-0.15.0}"
  "$VENVS/qurl/bin/python" - <<'EOF'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| device", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
EOF
  "$VENVS/llmc/bin/python" -c "import llmcompressor, torch; print('llmcompressor', llmcompressor.__version__, '| torch', torch.__version__)"
}

critic_patch() {   # S3: the critic loader uses the configured attention implementation (idempotent)
  "$PY_VERL" - "$VERL_SRC/verl/utils/model.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = 'attn_implementation="flash_attention_2",'
new = 'attn_implementation=getattr(model_config, "_attn_implementation", None) or "flash_attention_2",'
head, sep, tail = s.partition("def load_valuehead_model(")
body, nxt, rest = tail.partition("\n_architecture_to_auto_class")
if body.count(new) == 2:
    print("verl patch: already applied")
else:
    assert body.count(old) == 2, f"verl patch: expected 2 hard-coded attention settings, found {body.count(old)}"
    open(p, "w").write(head + sep + body.replace(old, new) + nxt + rest)
    print("verl patch: the critic loader now uses the configured attention implementation")
EOF
}

build_flash_attn() {   # S4: flash-attn 2.8.3 from source, SM90 only (the version the lock pins for torch 2.11 + CUDA 13)
  "$PY_VERL" -c "import flash_attn" 2>/dev/null && { echo "flash-attn already installed"; return; }
  local nvcc jobs half ram
  nvcc=$(command -v nvcc || find /usr/local -maxdepth 3 -path '*cuda*/bin/nvcc' 2>/dev/null | sort -V | tail -1 || true)
  if [ -z "$nvcc" ] || ! "$nvcc" --version | grep -q "release 13\."; then
    echo "no nvcc 13.x found: skipping the flash-attn build; the runs will use SDPA (bootstrap_node.sh installs the"
    echo "  CUDA 13.0 toolkit at /usr/local/cuda-13.0)"
    return
  fi
  export CUDA_HOME
  CUDA_HOME=$(dirname "$(dirname "$nvcc")")
  ram=$(free -g | awk '/Mem:/{print $2}')
  jobs=$((ram / 8)); half=$(($(nproc) / 2))
  [ "$jobs" -gt "$half" ] && jobs=$half
  [ "$jobs" -lt 1 ] && jobs=1
  echo "building flash-attn 2.8.3 with $nvcc, $jobs parallel jobs (can take 30-60 min)"
  uv pip install --python "$PY_VERL" ninja packaging psutil setuptools wheel
  FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=90 MAX_JOBS=$jobs NVCC_THREADS=2 \
    timeout 3h uv pip install --python "$PY_VERL" --no-build-isolation "flash-attn==2.8.3" \
    || echo "WARNING: the flash-attn build failed; the runs will use SDPA"
}

setup_verl() {
  local patch=0 noib=0 fa=skip
  while [ $# -gt 0 ]; do
    case "$1" in
      --critic-patch) patch=1 ;;
      --nccl-no-ib) noib=1 ;;
      --flash-attn) fa=${2:?build or skip}; shift ;;
      *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
  done
  command -v git > /dev/null || { echo "git is required (uv builds VeRL's git dependencies)" >&2; exit 1; }
  need_uv
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
  [ -d "$VERL_SRC/.git" ] || git clone --depth 1 --branch "$VERL_TAG" https://github.com/verl-project/verl.git "$VERL_SRC"
  test "$(git -C "$VERL_SRC" describe --tags --exact-match)" = "$VERL_TAG"
  (cd "$VERL_SRC" && UV_PROJECT_ENVIRONMENT="$VENV_VERL" uv sync --frozen --all-packages --extra vllm --extra fsdp \
     --python 3.12 --no-install-package flash-attn)
  [ $patch = 1 ] && critic_patch
  if [ $noib = 1 ] && ! grep -q '^NCCL_IB_DISABLE=1' "$HOME/.nccl.conf" 2>/dev/null; then
    echo "NCCL_IB_DISABLE=1" >> "$HOME/.nccl.conf"
    echo "NCCL: InfiniBand transport off for this user (~/.nccl.conf)"
  fi
  [ "$fa" = build ] && build_flash_attn
  "$PY_VERL" - <<'EOF'
import importlib.util, torch, vllm, transformers, verl, ray
print("verl", verl.__version__, "| vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| ray", ray.__version__,
      "| flash_attn installed:", importlib.util.find_spec("flash_attn") is not None)
EOF
}

record_verl() {   # record_verl <env.txt>: versions, devices and the VeRL commit and local patch, for every run's env.txt
  "$PY_VERL" - <<'EOF' | tee "$1"
import importlib.util, torch, vllm, transformers, verl, ray
fa = importlib.util.find_spec("flash_attn") is not None
print("verl", verl.__version__, "| vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| ray", ray.__version__)
print("flash_attn installed:", fa, "-> trainer attention:", "flash_attention_2" if fa else "sdpa")
print("devices:", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0), "| capability",
      torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", bool(torch.isfinite(x @ x).all()))
EOF
  git -C "$VERL_SRC" rev-parse HEAD | sed 's/^/verl commit /' | tee -a "$1"
  git -C "$VERL_SRC" diff --stat | sed 's/^/local patch: /' | tee -a "$1"
}

setup_gsm8k() {
  local data="$DATA_ROOT/gsm8k" env="$QURL_EXP/s3/env.txt"
  record_verl "$env"
  mkdir -p "$data"
  if [ ! -s "$data/train.parquet" ] || [ ! -s "$data/test.parquet" ]; then
    "$PY_VERL" "$VERL_SRC/examples/data_preprocess/gsm8k.py" --local_save_dir "$data"
  fi
  "$PY_VERL" - "$data" <<'EOF' | tee -a "$env"
import sys, pandas as pd
d = sys.argv[1]
tr, te = pd.read_parquet(f"{d}/train.parquet"), pd.read_parquet(f"{d}/test.parquet")
print("gsm8k train", len(tr), "| test", len(te))
print("example prompt:", tr.iloc[0]["prompt"][0]["content"][:160].replace("\n", " "))
EOF
  "$PY_VERL" -c "from huggingface_hub import snapshot_download; print('model at', snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"
}

setup_s4() {
  local s4="$QURL_EXP/s4" data="$DATA_ROOT/s4" ckpt=${CKPT_ROOT:-$QURL_EXP/s4/ckpt} sizes=${SIZES:-1.5b 7b} size s m out
  nvidia-smi -L > /dev/null 2>&1 || { echo "no working NVIDIA driver: run s4/bootstrap_node.sh first" >&2; exit 1; }
  echo "CPU cores $(nproc) | RAM $(free -g | awk '/Mem:/{print $2}') GB"
  mkdir -p "$ckpt" "$MODELS" "$data"
  local avail
  avail=$(df --output=avail -BG "$ckpt" | tail -1 | tr -dc 0-9)
  echo "free space for checkpoints at $ckpt: ${avail} GB"
  [ "$avail" -ge 800 ] || echo "WARNING: the full S4 plan needs about 800 GB for checkpoints and merged models"
  # The GPUs under load (memory, matmuls, host copies, NCCL), skipped once passed; a failing node stops here.
  local node="$s4/results/node" rc=0
  mkdir -p "$node"
  if [ ! -s "$node/check_node.txt" ] || grep -q '^FAIL' "$node/check_node.txt"; then
    "$PY_VERL" "$s4/check_node.py" --out "$node/check_node.txt" || rc=$?
    [ "$rc" = 2 ] && { echo "the node FAILED check_node.py ($node/check_node.txt)" >&2; exit 1; }
    [ "$rc" = 0 ] || echo "check_node.py: warnings ($node/check_node.txt); setup continues"
  fi
  for size in $sizes; do
    case "$size" in 7b) m=Qwen/Qwen2.5-Math-7B ;; 1.5b) m=Qwen/Qwen2.5-Math-1.5B ;; *) echo "size $size?" >&2; exit 2 ;; esac
    "$PY_VERL" -c "from huggingface_hub import snapshot_download; print('$m', '->', snapshot_download('$m'))"
    for s in 1.5 2; do   # FP32 UAQ checkpoints on the CPU, checked (bit-identical logits at s = 2)
      out="$MODELS/qwen2.5-math-$size-uaq$s"
      [ -f "$out/uaq.json" ] && { echo "UAQ checkpoint exists: $out"; continue; }
      CUDA_VISIBLE_DEVICES='' "$PY_VERL" -m qurl.uaq --model "$m" --s "$s" --out "$out"
    done
  done
  "$PY_VERL" -I "$s4/prepare_data.py" --out "$data"
  record_verl "$s4/env.txt"
  echo "nccl.conf: $(tr '\n' ' ' < "$HOME/.nccl.conf" 2>/dev/null)" | tee -a "$s4/env.txt"
  { cat "$data/data.json"; echo; } >> "$s4/env.txt"   # data.json has no final newline; run.sh appends to env.txt
}

case "${1:-}" in
  venvs) setup_venvs ;;
  verl) shift; setup_verl "$@" ;;
  gsm8k) setup_gsm8k ;;
  s4) setup_s4 ;;
  *) echo "usage: setup.sh venvs | verl [--critic-patch] [--nccl-no-ib] [--flash-attn build|skip] | gsm8k | s4" >&2
     exit 2 ;;
esac
echo "== setup $1 done $(date -Is)"
