# Data

This release contains code and one set of data: the 512 responses per model that the rollout tests sampled once and every rollout score uses (`experiments/h100/results/<tag>/responses.json`, token IDs only), which are frozen inputs ([frozen.md](frozen.md)). It does not include the other outputs of our runs (scores, metrics, logs, reports, weight dumps, checkpoints). Each experiment writes its outputs into `experiments/<folder>/results/` when it runs; its README lists them, and [paper_map.md](paper_map.md) names the file behind each reported number.

## Inputs

- **Models** are downloaded from the Hugging Face Hub on first use: Qwen2.5-0.5B-Instruct, Qwen2.5-Math-1.5B and Qwen2.5-Math-7B.
- **GSM8K** is prepared by VeRL's preprocessing script (`experiments/common/setup.sh gsm8k`); the rollout tests and the exact loop download the official files themselves.
- **DAPO-Math-17k, AIME 2024 and MATH-500** are prepared by `experiments/s4/prepare_data.py` (`setup.sh s4`), which records their sources and counts in `$DATA_ROOT/s4/data.json`.
- **UAQ checkpoints** are written from the models by `python -m qurl.uaq` (FP32, for the RL runs) or by `experiments/e0/make_uaq_checkpoints.py` (BF16, for the rollout tests).

## Outputs that other experiments read

Some experiments read what others wrote, by relative path under `experiments/`, so run them in this order:

- the rollout tests (`h100`) score the responses in `h100/results/<tag>/responses.json`, which ship for the paper's three tags (they sample new ones only for a tag without them), and write the score files and checkpoints that the Q/K/V-only test (`qkv`) and the re-rounding draws and vLLM 0.24 repeat (`rev` X6, X7) use with the same responses;
- the GSM8K PPO runs (`s3`) come before the revision jobs that compare with them (`rev`);
- the exact loop's `s2_train.py` is code that the rounding test (`rev` X4) imports, not an output.

Each README says what its scripts need and where they look for it.

## Hashes of inputs

A few frozen scripts check the hashes of their inputs at run time ([frozen.md](frozen.md)). The Q/K/V-only test checks the rollout tests' responses against the hashes of the responses its registration used, which are the files that ship; responses sampled again pass that check only if they are byte-identical to ours, and [`experiments/qkv/README.md`](../experiments/qkv/README.md) says what happens otherwise and how to run the test on new responses.
