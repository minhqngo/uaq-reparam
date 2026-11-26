# as_run: the experiment code as it ran

This folder holds the code of `experiments/` exactly as it produced the paper's results: every script, module, configuration and hash file, without outputs or notes. Afterwards the code the experiments shared (two diverged VeRL extensions, several copies of the INT8 quantizer, four UAQ checkpoint scripts, the R5 checks, setup and queue scripts) was reorganized into the `qurl` package and `experiments/common/`, and each experiment folder kept its drivers.

The tests compare the reorganized code with this copy ([`docs/frozen.md`](../docs/frozen.md)):

- the `qurl` package's tests marked `as_run` load these files and compare quantizer, worker extension, loss, optimizer and UAQ checkpoints bit for bit ([`qurl/README.md`](../qurl/README.md#tests));
- [`experiments/tests/shell/trace.sh`](../experiments/tests/shell/trace.sh) runs these launchers and the reorganized ones with a stand-in Python and compares the commands they issue.

To run an experiment, use the reorganized code in [`experiments/`](../experiments/README.md). The scripts here assume the layout they ran in: each experiment's code in `~/qurl/<folder>` and the environments in `~/venvs/`.
