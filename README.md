# Update-Aware Quantization Is an Optimizer Reparameterization: code

Code for the paper *Update-Aware Quantization Is an Optimizer Reparameterization: Scale Invariance and Update Tracking in Quantized-Rollout Reinforcement Learning*: numerical checks of its theory, and the code of every experiment, with tests.

QuRL (Li et al., ICLR 2026, [arXiv:2602.13953](https://arxiv.org/abs/2602.13953)) trains language models with reinforcement learning from INT8 or FP8 rollouts, and proposes Update-Aware Quantization (UAQ): divide the query, key and value weights by s and multiply the preceding normalization gain by s, to reduce quantization error s-fold and amplify updates s-fold. The paper shows that:

- UAQ leaves absmax-scaled quantized rollouts unchanged when the scales are recomputed from the rescaled tensors and can represent s (Theorem 1), so there it cannot reduce quantization error;
- training with UAQ equals training without it at per-group optimizer settings (Theorem 2), so its effects are an optimizer reparameterization, chiefly larger learning rates on Q/K/V;
- re-quantized rollouts track small weight updates in expectation, and the rounding error persists (Section 5).

The experiments test each claim on real implementations: vLLM's INT8 and FP8 kernels, an exact training loop, VeRL with INT8 rollouts re-quantized at every weight sync, and QuRL's DAPO setting at 1.5B and 7B on eight GPUs.

This release contains code, and one set of data: the responses that the rollout tests sampled once and score, so that those tests and the registered analyses run on the paper's inputs. It does not include the other outputs, logs or checkpoints of our runs; each experiment writes its own outputs into `experiments/<folder>/results/` when it runs ([docs/data.md](docs/data.md)).

## Layout

| Path | Contents |
|---|---|
| [`qurl/`](qurl/README.md) | the `qurl` package: QuRL in plain PyTorch, and the code the experiments share (INT8 quantizer, UAQ checkpoints, the R5 optimizer, the VeRL extension) |
| [`experiments/`](experiments/README.md) | one folder per experiment, shared scripts in `common/`, regression tests in `tests/` |
| [`sanity_checks/`](sanity_checks/README.md) | float64 checks of the theorems on toy models |
| [`docs/`](docs) | [paper map](docs/paper_map.md) (every result and the code that produces it), [environments](docs/environments.md), [frozen files and the as-run code](docs/frozen.md), [data](docs/data.md) |
| [`as_run/`](as_run/README.md) | the experiment code exactly as it produced the paper's results, before its shared parts were reorganized into `qurl/` and `experiments/common/`; the tests compare the two |
| `paper/figures/` | the scripts that draw the paper's two data figures from the experiments' outputs |

## Quick start

**Find a result.** [`docs/paper_map.md`](docs/paper_map.md) lists every table, figure and claim of the paper with the experiment that runs it and the analysis that computes it.

**Check the theory** (NumPy only, a few seconds per script):

```bash
python sanity_checks/uaq_equivalence.py
```

**Run the tests** (CPU only): the package's tests compare the reorganized code with the as-run code bit for bit, the experiment tests check the frozen analyses, and the launch traces compare every launcher's commands with the as-run launchers'. The commands are in [`docs/environments.md`](docs/environments.md#tests).

**Run an experiment.** Build the environments ([`docs/environments.md`](docs/environments.md)), then follow the experiment's README. For example, the exact training loop on one GPU:

```bash
bash experiments/common/setup.sh venvs
bash experiments/s2/s2_run.sh lr1e-6 --lr 1e-6
```

## Frozen analyses and the as-run code

The pre-registered analyses are frozen: they are byte for byte as registered, and [`experiments/frozen.sha256`](experiments/frozen.sha256) lists their hashes. The experiments' shared code was reorganized after the runs, and every reorganized piece is tested against the code as it ran, kept in [`as_run/`](as_run/README.md). [`docs/frozen.md`](docs/frozen.md) explains both.
