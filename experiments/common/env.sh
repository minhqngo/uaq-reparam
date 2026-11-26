# shellcheck shell=bash
# Paths shared by the experiment scripts. Source it from a script in experiments/<exp>/:
#     . "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"
# Every value can be set in the environment beforehand; the defaults are the layout the experiments ran with:
#   QURL_EXP     this checkout's experiments/ folder (found from this file); results go to $QURL_EXP/<exp>/results
#   QURL_SRC     the qurl package (qurl/src), put on PYTHONPATH so that VeRL's Ray workers and vLLM's worker processes
#                import qurl.verl from it (the package is never installed into the VeRL environment)
#   VENVS        the virtual environments made by common/setup.sh: qurl (vLLM), llmc (llm-compressor), verl (VeRL)
#   DATA_ROOT    datasets: gsm8k/ (VeRL's GSM8K parquet files), s4/ (DAPO-Math-17k, AIME 2024, MATH-500)
#   MODELS       the FP32 UAQ checkpoints of the RL experiments (python -m qurl.uaq)
#   S1_WORK      S1's working folder (BF16 UAQ and INT8 W8A8 checkpoints, per-model scratch)
#   HF_HOME      Hugging Face cache (models are downloaded on first use)
QURL_EXP=${QURL_EXP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
QURL_SRC=${QURL_SRC:-$(cd "$QURL_EXP/../qurl/src" && pwd)}
VENVS=${VENVS:-$HOME/venvs}
PY_QURL=${PY_QURL:-$VENVS/qurl/bin/python}
PY_LLMC=${PY_LLMC:-$VENVS/llmc/bin/python}
PY_VERL=${PY_VERL:-$VENVS/verl/bin/python}
DATA_ROOT=${DATA_ROOT:-$HOME/data}
MODELS=${MODELS:-$HOME/qurl/models}
S1_WORK=${S1_WORK:-$HOME/e0_work}
export QURL_EXP QURL_SRC VENVS DATA_ROOT MODELS S1_WORK
case ":${PYTHONPATH:-}:" in
  *":$QURL_SRC:"*) ;;
  *) export PYTHONPATH="$QURL_SRC${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
