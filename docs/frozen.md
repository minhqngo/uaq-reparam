# Frozen files and the as-run code

Two promises keep the results checkable after the code was reorganized.

1. **Frozen files never change.** The pre-registered analyses were fixed before their data existed, and a few inputs are checked by hash at run time. These files are byte for byte as registered, at their original paths.
2. **The reorganized code does what the as-run code did.** [`as_run/`](../as_run/README.md) holds the experiment code exactly as it produced the paper's results. Every piece of the reorganized code that replaced as-run code is tested against it.

## The frozen files

[`experiments/frozen.sha256`](../experiments/frozen.sha256) lists them with their SHA-256 hashes. Three entries are data: the responses that the rollout tests sampled once and score, which ship with the code. Check them all with:

```bash
cd experiments && sha256sum -c frozen.sha256
```

| File | What it is | Its hash is also pinned in |
|---|---|---|
| `s3/h1_analysis.py`, `s3/h23_analysis.py` | analyses of the GSM8K PPO hypotheses H1-H3 | their registration (summarized in the paper's Appendix F) |
| `e2/e2_static.py`, `e2/e2_dynamic.py`, `e2/e2_policy.py` | the tracking analyses of the recorded run | their registration (summarized in the paper's Appendix F) |
| `rev/x3_analysis.py` ... `rev/x7_analysis.py` | analyses of the revision jobs | `experiments/rev/registration.sha256` (checked by `rev/queue.sh` before any job) |
| `s4/s4_analysis.py`, `s4/s4_m1_ties.py` | the DAPO analysis plan and its addendum | `experiments/s4/s4_analysis.sha256`, `s4_m1_ties.sha256` (checked by `s4/gates.sh`) |
| `qkv/qkv_analysis.py` | the Q/K/V-only test's analysis | `experiments/qkv/registration.sha256` |
| `qkv/eager_analysis.py` | the analysis of the test's eager-mode follow-up (the s = 2 check without torch.compile) | `experiments/qkv/registration_eager.sha256` (checked by `qkv/eager_run.sh`) |
| `h100/analyze_s1.py` | the rollout tests' ratios | `qkv/qkv_analysis.py`, which imports it only if its hash matches |
| `h100/results/<tag>/responses.json` (3 models; data, token IDs only) | the 512 sampled responses every rollout score uses | `qkv/qkv_analysis.py` and `qkv/qkv_run.sh` |
| `s2/s2_train.py` | the exact loop, which the rounding test imports | `rev/preflight.sh` (`S2_SHA`) |

**Why paths stay.** Frozen files find each other and their data by relative path: `qkv_analysis.py` loads `../h100/analyze_s1.py` and `../rev/x6_analysis.py` and reads `../h100/results/`, and `rev/x4_run.sh` points `x4_train.py` at `experiments/s2/` for `s2_train.py`. Some of their docstrings name files of the old layout or documents that are not part of this release: for example, `s4_analysis.py` cites the analysis plan of "experiments/s4/README.md", whose registered text is not part of this release (the release's [s4 README](../experiments/s4/README.md) summarizes it), and `e2_static.py` names `qurl_verl.int8_rollout.quantize_rows`, now `qurl.quant.quantize_rows`. Those strings are part of the registered bytes and stay.

**What checks them.** [`experiments/tests/test_frozen.py`](../experiments/tests/test_frozen.py):

- every file matches the manifest;
- every pin in the registration files and scripts above names the manifest's hash (the hashes of the H1-H3 and tracking analyses are pinned only in their registration records, which this release does not include, so those five checks are skipped);
- `qkv_analysis.py`'s run-time pins name the manifest's hashes;
- each analysis that has a `--self-test` passes it.

## The as-run code and how the reorganized code is checked against it

Before the reorganization, the experiments carried their own copies of shared code: two diverged VeRL extensions (`as_run/experiments/s3/qurl_verl/` and `as_run/experiments/s4/qurl_verl/`), four UAQ checkpoint scripts, several copies of the INT8 quantizer, two R5 exactness checks and per-experiment setup and queue scripts. The reorganization moved the shared code into the `qurl` package and `experiments/common/`, and left each experiment folder its drivers.

Two kinds of check compare the reorganized code with `as_run/`, on a CPU:

| Check | What it compares | Where |
|---|---|---|
| Equivalence tests (pytest marker `as_run`) | They load the as-run files and compare bit for bit: the INT8 quantizer and the W8A8 configuration; the worker extension that re-quantizes vLLM's INT8 weights at every sync, on a fake vLLM model (codes, scales, forwarded tensors, log lines and dumps, per sync), in S3's mode against S3's extension and in the default mode against S4's; the ACR loss, its gradients and metrics; the R5 optimizer (weights after several AdamW steps, for s = 1, 1.5 and 2, binding and non-binding clips; FP32 norm against S3's, FP64 against S4's; and 1-3 processes under FSDP2 against S4's multi-process test); and the UAQ checkpoints, byte for byte, against the S3, S4 and rollout-test scripts | `qurl/tests/test_as_run_*.py`, `test_optim_mp.py`, `test_quant.py`, `test_loss.py`, `test_uaq.py` |
| Launch traces | The as-run scripts (in the layout they ran in) and the reorganized ones run the same scenarios with a stand-in Python, `torchrun` and `nvidia-smi`. The traces hold every interpreter call (VeRL's full command line included), the environment the trainer starts with, and every file the scripts write. Their difference must equal a reviewed diff per scenario. 33 scenarios: S3 pilots and arms R1-R6, DAPO runs, the recorded run, the rollout tests, the exact loop, the revision jobs X1-X7, the queues' plans and dry runs, preflight | `experiments/tests/shell/trace.sh`, `expected/*.diff` |

### Two flags carry the differences between the experiments

The S3 and S4 extensions had diverged. The reorganized extension does both, and the launchers set two environment variables so that every experiment runs the code path it ran:

| Variable | Set by | Effect |
|---|---|---|
| `QURL_REFIT_S3_COMPAT=1` | `s3/pilot.sh`, so every run launched through it: the GSM8K PPO runs, the recorded run and the revision jobs' RL runs | the INT8 refit logs per bucket in S3's format and writes no claim files, and the INT8 dump is taken at syncs 1-2 of every attempt, as S3's extension did. Without it, the extension behaves as S4's |
| `QURL_CLIP_NORM=fp32` or `fp64` | `s3/pilot.sh` sets `fp32`; `s4/run.sh` sets `fp64` (the default) | the R5 clip norm: S3's FP32 norm of stacked per-tensor norms (single process; refused with several), or S4's float64 sums of squares, summed over the FSDP shard group |

### Accepted differences

- `python -m qurl.uaq` writes the same FP32 checkpoint bytes as S3's script, but its `uaq.json` records S4's exact check (rescaling by 2 must leave the logits bit-identical) instead of S3's fixed tolerance.
- `experiments/common/setup.sh venvs` pins vLLM 0.33.0 and llm-compressor 0.15.0, the versions the runs recorded; the as-run setup installed the latest release, which resolved to them at the time.

### What the CPU checks cannot cover

- The GPU code paths themselves: the equivalence tests replace VeRL and vLLM with stand-ins and run on a CPU (two tests need CUDA).
- The DAPO runs' 8-GPU paths beyond the tests with 1-3 processes: several vLLM replicas claiming syncs, and an all-gather over 8 ranks.
- `experiments/s4/bootstrap_node.sh` on a fresh node, and the flash-attention build.
