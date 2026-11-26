# Paper map: every result and the code that produces it

Each row names a table, figure or claim of the paper, the code that runs the experiment, the analysis that computes the reported numbers, and the file it writes. Folder names are the experiments' working names: `h100` (rollout invariance), `s2` (exact training loop), `e2` (tracking run), `s3` (GSM8K PPO), `rev` (seven later jobs, X1-X7), `s4` (DAPO), `qkv` (the rollout test on the Q/K/V weights alone). Output paths are under `experiments/`. Every analysis marked "frozen" was fixed before its data existed ([frozen.md](frozen.md)). Each experiment's README gives the commands.

## Theory checks (Sections 3-5, Appendices A and E)

| Paper | Claim | Code | Output |
|---|---|---|---|
| Appendix E, Table "Numerical checks of the theory": Theorem 1 row | the invariance on one layer (1,024 inputs, 512 outputs, 64 tokens), INT8 and FP8; a SmoothQuant-style per-channel scaling as contrast | `sanity_checks/uaq_equivalence.py` | stdout |
| Appendix E: Theorem 2, supervised toy model | 300 steps with SGD and Adam; the ε clause | `sanity_checks/uaq_equivalence.py` | stdout |
| Appendix E: Corollary (pipeline), and the toy QuRL loop's list | INT4 rollouts, GRPO, TIS, ACR, AdamW, global-norm clipping; the matched run agrees to 3e-10 | `sanity_checks/uaq_pipeline_equivalence.py` | stdout |
| Appendix E: capture and layer propositions | flip rate \|d\|/Δ, regression slope, aligned correlation 0.75 | `sanity_checks/rtn_tracking.py` | stdout |
| Appendix E: persistence and schemes propositions | correlations 1-6a(1-a), variance ratio, rms partial sums of RTN, delta, stochastic rounding and error feedback | `sanity_checks/tracking_schemes.py` | stdout |
| Appendix A.1, Table 3 ("Relative output error before and after UAQ in a single float64 layer") | where the invariance fails (NVFP4, MXFP4, static scales, direct FP8 cast, BF16 storage) | `sanity_checks/uaq_edge_cases.py` | stdout |
| Appendix A.4, Table "Rollout-quantization schemes" | analytic; its per-step variances are checked by `tracking_schemes.py` | | |
| Appendix C.5, "Exploratory simulation", and Figure 1 (b) | synthetic rows stored in BF16 or FP32, moved by Adam | `experiments/e2/bf16_update_sim.py`, `bf16_lattice_sim.py` | `e2/results/bf16_*_sim.txt` |

The sanity checks are float64 scripts with no inputs; each prints its checks ([`sanity_checks/README.md`](../sanity_checks/README.md)).

## Section 6.1 and Appendix C.2: rollout invariance

| Paper | Code | Analysis | Output |
|---|---|---|---|
| Table "UAQ on vLLM's quantized kernels" (identity columns) and the token counts | `experiments/h100/s1_run.sh <model> <tag>` for `qwen0.5b-instruct`, `math1.5b`, `math7b` (scorer and checkpoint scripts in `experiments/e0/`) | `experiments/e0/analyze_e0.py` | `h100/results/<tag>/summary.txt` |
| same table, ratio columns with 95% CIs (paired bootstrap) | as above | `experiments/h100/analyze_s1.py` (frozen) | `h100/results/<tag>/s1_analysis.txt` |
| the table's dagger: FP8 run-to-run variation at 1.5B | `experiments/h100/repeat_fp8.sh` | `analyze_e0.py` | `h100/results/math1.5b/` |
| Section 6.1, "The registered check on vLLM 0.24 confirms both INT8 results at 0.5B"; Appendix C.2, "vLLM 0.24 check" (ratios 0.999 and 0.991) | `experiments/rev/x7_run.sh` (X7) | `experiments/rev/x7_analysis.py` (frozen) | `rev/results/x7_s1_vllm024/x7_analysis.txt` |
| re-rounding draws: FP8 ratios against ten draws at s = 1.45 ... 1.55, with verdicts consistent, borderline and systematic | `experiments/rev/x6_run.sh` (X6) | `experiments/rev/x6_analysis.py` (frozen) | `rev/results/x6_fp8null/`, `x6_analysis.txt` |
| at s = 1.5, 4.0-4.3% of the INT8 and 2.0-2.6% of the FP8 per-tensor codes re-rounded; at s = 2, none, with INT8 scales exactly halved | `make_uaq_checkpoints.py` (via `s1_run.sh`; a reference per-channel absmax quantizer in FP32), `compare_int8_codes.py` (the codes llm-compressor stored: 5.4-5.7% differ at s = 1.5) | | `h100/results/<tag>/checkpoints.jsonl`, `int8_codes.txt` |
| Section 6.1, "A registered test quantizes those layers alone" (ratios 1.005, 1.011, 0.949); Table 7 ("Registered UAQ test with INT8 W8A8 on Q/K/V alone"): ratios, the Q/K/V share of the mismatch, QuRL's whole-model reference, the draws; Appendix C.2, "Registered test of Q/K/V alone" | `experiments/qkv/qkv_run.sh` (the rollout tests' responses, scorer and checkpoints; `make_int8_qkv.py` restricts the INT8 checkpoints to Q/K/V) | `experiments/qkv/qkv_analysis.py` (frozen) | `qkv/results/qkv_analysis.txt` |
| Appendix C.2, the s = 2 follow-up with torch.compile and CUDA graphs off | `experiments/qkv/eager_run.sh` (`eager_score.py`) | `experiments/qkv/eager_analysis.py` (frozen) | `qkv/results/eager/eager_analysis.txt` |
| Appendix C.2, post hoc: every s = 2 difference lies in the first three responses submitted | the score files of the two runs above | computed post hoc from the score files; no script | |

## Section 6.2 and Appendix C.3: exact training loop

| Paper | Code | Analysis | Output |
|---|---|---|---|
| Table 8 ("Exact test of Corollary 3 at s = 2") | `experiments/s2/s2_run.sh lr1e-6 --lr 1e-6` and `lr1e-5 --lr 1e-5` (loop: `s2_train.py`, frozen) | `experiments/s2/s2_compare.py` | `s2/results/<config>/compare.txt` |
| "Additional results": clipping, TIS and ACR counts | as above | per-step logs | `s2/results/<config>/<arm>/log.jsonl` |
| VeRL's actor: R5 and an R4 repeat match R4 in all 494M parameters; gradient norms 3.859, 2.573, 3.110 | `experiments/common/r5_check.sh gsm8k` | `experiments/common/r5_check.py compare` | `s3/results/r5_check/compare.txt` |
| rounding test at s = 1.5: "noise-like", "seed-bounded", "saturated"; ratios 0.98-1.01 | `experiments/rev/x4_run.sh` (X4; loop: `x4_train.py` on `s2_train.py`) | `experiments/rev/x4_analysis.py` (frozen) | `rev/results/x4_rounding/x4_report.txt`, `x4_metrics.json` |

## Section 6.3 and Appendix C.5: tracking and persistence

| Paper | Code | Analysis | Output |
|---|---|---|---|
| Table 9 ("Registered tracking tests"), stored-checkpoint rows | (the three models' checkpoints) | `experiments/e2/e2_static.py` (frozen) | `e2/results/static.txt`, `static.json` |
| same table, master-weight rows; Figure "The instrumented run" (a); partial sums of RTN, stochastic rounding and error feedback | `experiments/e2/e2_run.sh` (one R3 run with weight dumps; `e2_dump.py`) | `experiments/e2/e2_dynamic.py` (frozen) | `e2/results/e2_r3_s1/dynamic.txt`, `dynamic.json` |
| same table, policy-space rows; probe mismatch 0.057 → 0.20 | as above | `experiments/e2/e2_policy.py` (frozen) | `e2/results/e2_r3_s1/policy.txt`, `policy.json` |
| Figure "The instrumented run" | | `paper/figures/fig_e2.py` (reads `dynamic.json` and `bf16_update_sim.txt`) | `paper/figures/fig_e2.pdf` |
| the run's late accuracy, 50.6% | as above | `experiments/s3/summarize_pilot.py` | `e2/results/e2_r3_s1/summary.txt` |

## Section 6.4 and Appendices C.6, C.7, F: GSM8K PPO

| Paper | Code | Analysis | Output |
|---|---|---|---|
| reproduction at 10^-5: 0.0% and 2.9%; pilots' KL at 10 steps | `experiments/s3/pilot.sh` (`ARM=R1` or `R3`, learning rate 1e-5) | `experiments/s3/summarize_pilot.py` | each run's folder under `s3/results/` |
| Table "Registered tests and main contrasts", H1 rows; Appendix F's table, H1 rows | `experiments/s3/uaq_queue.sh` (`--plan main`, then `--plan seeds45`) | `experiments/s3/h1_analysis.py --seeds 1 2 3 4 5` (frozen) | `s3/results/h1_analysis.txt` |
| same tables, H2 and H3 rows, k3 ratio of ratios, final accuracy, R4 - R3 | as above | `experiments/s3/h23_analysis.py` (frozen) | `s3/results/h23_analysis.txt` |
| Table 10 ("UAQ results by arm") | as above | the run table of `h23_analysis.py` (late and final accuracy, mean k3 per run), averaged per arm | `s3/results/h23_analysis.txt`; per run, `uaq_R<arm>_s<seed>/summary.txt` |
| Figure 2 ("All 22 UAQ runs") | as above | `paper/figures/fig_s3_curves.py` (reads every run's `metrics.jsonl`) | `paper/figures/fig_s3_curves.pdf` |
| the INT8 gap, 4.9 points (exploratory), complete separation of BF16 and INT8 runs | as above | computed from the runs' late accuracies (`summary.txt`); no script | |
| stall test: 6 and 4 stalls in 30 seeds, McNemar p = 0.75 | `experiments/rev/x5_run.sh` (X5, 70 runs of 29 steps) | `experiments/rev/x5_analysis.py` (frozen) | its report, from the runs in `rev/results/x5/` |
| Table 11 ("Registered training and scoring contrasts on the R1 and R3 reruns": T, C3, C1, D, G), the scorer gate | `experiments/rev/x3_run.sh` (X3: reruns with checkpoints, `merge_fp32.py`, `score_gsm8k.py`) | `experiments/rev/x3_analysis.py` (frozen) | its report, from the runs in `rev/results/x3/` |
| Table 12 ("VeRL's validation scores for the original runs and checkpoint reruns") | as above, and the original runs | VeRL's own validation in each run's `metrics.jsonl` | `rev/results/x3/<run>/`, `s3/results/<run>/` |

## Section 7 and Appendix D: DAPO at 1.5B and 7B

| Paper | Code | Analysis | Output |
|---|---|---|---|
| Table 2 ("Registered DAPO tests": M1, M2) | `experiments/s4/queue.sh` (each run by `run.sh`, after `gates.sh`) | `experiments/s4/s4_analysis.py` (frozen) | its report |
| M1 without the BF16 ties: 1.49-1.51 at 1.5B | as above | `experiments/s4/s4_m1_ties.py` (frozen) | its report |
| Table 13 ("BF16 evaluation of the final DAPO checkpoints") | `experiments/s4/finish.sh` (merge, then `eval.py`) | `eval.py` | each run's `eval.json`; the base models' in `base_7b/`, `base_1.5b/` |
| Table 14 ("All registered descriptive contrasts": bootstrap intervals, greedy scores, reward AUC, early reward) | as above | `s4_analysis.py` | its report |
| run-to-run variation of the 25-step runs; instability episodes | the 25-step runs (`s4m_*` in the plan) | `s4_analysis.py`, `summarize.py` | |

## Appendices B, C.1 and F

- **Appendix B** reads values from QuRL's paper and figures; no code here produced them. Its DAPO comparisons come from Section 7's outputs.
- **Appendix C.1, Table "Compute per experiment"** comes from the runs' timing logs (`metrics.jsonl`'s `timing_s/*`, `run.log`, the job logs).
- **Appendix F.** [`experiments/frozen.sha256`](../experiments/frozen.sha256) lists every frozen analysis with its hash. `rev/registration.sha256`, `s4/s4_analysis.sha256`, `s4/s4_m1_ties.sha256`, `qkv/registration.sha256` and `qkv/registration_eager.sha256` hold the hashes that the registrations pinned; `rev/queue.sh`, `s4/gates.sh` and `qkv/eager_run.sh` check them before running.

## Not reported in the paper

- `experiments/rev/x1_base.sh` (X1) scores the base model and the GSM8K runs' UAQ checkpoint in both formats. The base model's scores are the step-0 values of the scorer gate in Appendix C.7 (`x3_analysis.py`); its other results are not reported.
- `experiments/rev/x2_e2dumps.sh` (X2) scores the recorded run's weight dumps in both formats; `x3_analysis.py`'s report includes them as a descriptive section.
