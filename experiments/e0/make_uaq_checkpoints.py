"""S1 step 1: UAQ checkpoints (W_{Q,K,V} / s, input_layernorm gain * s) stored in the source dtype (BF16).

Usage: python make_uaq_checkpoints.py <hf_model_id> <out_root> <s> [<s> ...]

Writes <out_root>/uaq_s<s> for each s and prints one JSON line per s with the share of per-channel INT8 and
per-tensor FP8 Q/K/V codes that the BF16 re-rounding of W / s changes (Theorem 1 says: zero, in exact arithmetic).
The work is done by qurl.uaq.make_source_checkpoints in the qurl package (qurl/src), found relative to this file;
`python -m qurl.uaq --storage source ...` does the same.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qurl" / "src"))
from qurl.uaq import make_source_checkpoints  # noqa: E402


def main():
    make_source_checkpoints(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]])


if __name__ == "__main__":
    main()
