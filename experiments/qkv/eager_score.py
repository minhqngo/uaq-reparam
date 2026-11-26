"""QKV addendum: S1's scorer (e0_logprobs.py score), unchanged, with vLLM's torch.compile and CUDA graphs off.

Usage (S1's vLLM venv): python eager_score.py <e0_dir> <model_dir> <responses.json> <out.json> [--shuffle]

Imports S1's e0_logprobs.py from <e0_dir> and replaces only the vLLM LLM constructor it calls by one that adds
enforce_eager=True (vLLM then sets compilation mode NONE and CUDA-graph mode NONE). Every other setting is S1's:
BF16, max_model_len 1024, seed 0, gpu_memory_utilization 0.6, prefix caching off, quantization read from the
checkpoint, and the same teacher-forced scoring and output file.
"""
import argparse
import os
import sys


def load_e0(e0_dir):
    """S1's e0_logprobs module, with its LLM constructor wrapped to add enforce_eager=True."""
    sys.path.insert(0, os.path.abspath(e0_dir))
    import e0_logprobs as e0
    real_llm = e0.LLM

    def eager_llm(**kwargs):
        kwargs["enforce_eager"] = True
        return real_llm(**kwargs)

    e0.LLM = eager_llm
    return e0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("e0_dir")
    ap.add_argument("model")
    ap.add_argument("responses")
    ap.add_argument("out")
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    e0 = load_e0(a.e0_dir)
    e0.score(argparse.Namespace(model=a.model, responses=a.responses, out=a.out, quant="none", shuffle=a.shuffle,
                                seed=0))
    # As in S1: vLLM's teardown can abort after the result is written atomically; skip finalization.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
