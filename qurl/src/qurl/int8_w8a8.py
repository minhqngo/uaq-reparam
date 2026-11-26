"""The INT8 W8A8 rollout format shared by every quantized-rollout experiment, without any VeRL or vLLM import.

QuRL's INT8 rollout (and S1's llm-compressor checkpoints) quantize every decoder linear weight per output channel
(symmetric absmax, int8) and every activation per token (dynamic, symmetric); lm_head stays in BF16. vLLM runs such a
model through its compressed-tensors loader, configured by int8_w8a8_config.json. The worker extension
(qurl.verl.int8_rollout) re-quantizes the synced weights with qurl.quant.quantize_rows; this module holds what the
extension and the launch scripts share: the names of the quantized weights and the Hydra override that configures vLLM.

Command line (used by the launch scripts to build the override):
    python -m qurl.int8_w8a8 hf-overrides [--max-pos N] [--bf16]
prints vLLM's hf_overrides as compact JSON: {"quantization_config": ...} for the INT8 rollout, plus
"max_position_embeddings" when --max-pos is given; --bf16 leaves the quantization config out (S4's BF16 arms).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("int8_w8a8_config.json")

# A synced Hugging Face weight that the rollout holds in INT8: the seven linear weights of every decoder layer.
LINEAR = re.compile(r"^(?P<prefix>.*layers\.(?P<layer>\d+)\.)(?P<block>self_attn|mlp)\."
                    r"(?P<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")
# vLLM fuses q/k/v into qkv_proj and gate/up into gate_up_proj: (fused module, shard index or None).
FUSED = {"q_proj": ("qkv_proj", 0), "k_proj": ("qkv_proj", 1), "v_proj": ("qkv_proj", 2),
         "gate_proj": ("gate_up_proj", 0), "up_proj": ("gate_up_proj", 1),
         "o_proj": ("o_proj", None), "down_proj": ("down_proj", None)}
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def quantization_config() -> dict:
    """The compressed-tensors config vLLM loads the INT8 W8A8 rollout model with."""
    with open(CONFIG_PATH) as f:
        return json.load(f)


def hf_overrides(max_position_embeddings: int | None = None, quantized: bool = True) -> str:
    """vLLM's hf_overrides as compact JSON, exactly as the launch scripts pass it through Hydra."""
    overrides = {}
    if quantized:
        overrides["quantization_config"] = quantization_config()
    if max_position_embeddings is not None:
        overrides["max_position_embeddings"] = int(max_position_embeddings)
    return json.dumps(overrides, separators=(",", ":"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="The INT8 W8A8 rollout's vLLM overrides.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ho = sub.add_parser("hf-overrides", help="print vLLM's hf_overrides as compact JSON")
    ho.add_argument("--max-pos", type=int, default=None, help="max_position_embeddings to set (S4: 32768)")
    ho.add_argument("--bf16", action="store_true", help="no quantization config (a BF16 rollout)")
    a = ap.parse_args(argv)
    if a.cmd == "hf-overrides":
        print(hf_overrides(a.max_pos, quantized=not a.bf16))


if __name__ == "__main__":
    main()
