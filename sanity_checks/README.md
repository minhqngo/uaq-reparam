# sanity_checks: numerical checks of the theory

Six standalone scripts check the paper's theorems and propositions in float64 on single layers and toy models. They need only NumPy, take no input, run in under ten seconds each on a CPU, and print each check with its prediction. They test the mathematics; the experiments in `experiments/` test real implementations.

```bash
python sanity_checks/uaq_equivalence.py
```

| Script | What it checks | Paper |
|---|---|---|
| `uaq_equivalence.py` | Theorem 1: rescaling W by 1/s and the activations by s leaves absmax INT8 and FP8 quantization's output unchanged on a layer of 1,024 inputs, 512 outputs and 64 tokens, for s in {0.7, 1.5, 2, 4}; a SmoothQuant-style per-channel scaling as contrast. Theorem 2 on a supervised toy model over 300 steps: exact for SGD at learning rates s² and 1/s², and for Adam only with the ε clause | Appendix E, Table "Numerical checks of the theory" |
| `uaq_edge_cases.py` | Where Theorem 1's conditions fail: NVFP4-like two-level scales, MXFP4's power-of-two block scales, a static activation scale calibrated before UAQ, a direct FP8 cast, BF16 storage of W/s; the relative output error of one layer (1,024 inputs, 256 outputs, 64 tokens) for s in {1, 1.5, 2, 3} | Appendix A.1, Table 3 ("Relative output error before and after UAQ in a single float64 layer") |
| `uaq_pipeline_equivalence.py` | Corollary (pipeline) on a toy QuRL loop: INT4 rollouts, GRPO advantages, decoupled PPO with TIS and ACR, AdamW with global-norm clipping. UAQ against the matched settings without UAQ (identical actions, weights within about 3e-10 after 2,400 updates), and against matched learning rates with ordinary clipping and plain settings | Appendix E (the toy QuRL loop) |
| `rtn_tracking.py` | Re-quantizing master weights with per-row absmax INT8 after small updates: the flip rate equals \|d\|/Δ, the quantized change is unbiased, and its signal-to-noise ratio depends on how coherent the update is with the inputs | Appendix E (capture and layer propositions), Appendix A.3 |
| `tracking_schemes.py` | Persistence of the rounding error (correlation 1-6a(1-a), constant variance) and the partial sums of four rollout-quantization schemes (RTN, delta, stochastic rounding, error feedback) under a random-walk and a coherent drift | Appendix E (persistence and schemes propositions), Appendix A.4 |
| `selection_bias_metric.py` | QuRL's Fig. 4(b) statistic, the mean of μ - π over tokens sampled from μ, is positive even for exchangeable perturbations of the same logits: a sampling artifact that scales with \|\|μ - π\|\|² | an additional check, not used in the paper |

Each script's docstring states the claim, the setting and what the output should show.
