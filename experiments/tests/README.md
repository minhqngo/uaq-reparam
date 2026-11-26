# experiments/tests: regression tests of the experiment code

Two suites keep the experiment code honest after its reorganization ([docs/frozen.md](../../docs/frozen.md) explains what each proves). Neither needs a GPU.

| Suite | Checks | Needs |
|---|---|---|
| `test_frozen.py` | every frozen file matches `experiments/frozen.sha256`; every pin of it in the registration files and scripts agrees; each frozen analysis's `--self-test` passes | Python 3; NumPy, torch and transformers for some self-tests (skipped without them) |
| `shell/trace.sh` | every launcher, run with a stand-in Python against its as-run version in [`as_run/`](../../as_run/README.md), issues the same commands, up to the reviewed differences in `shell/expected/` | bash, Python |

```bash
cd experiments/tests
python -m pytest
bash shell/trace.sh                                        # all scenarios; or name some: bash shell/trace.sh s3_arm_R5
UPDATE=1 bash shell/trace.sh <scenario>                    # rewrite a scenario's expected diff, then review it
```

`conftest.py` holds the helpers: running a script isolated (`python -I`) and comparing reports. Five pin checks are skipped: the hashes of the H1-H3 and tracking analyses are pinned only in their registration records, which this release does not include. The package's own tests, including the bit-for-bit comparisons with the as-run code, are in [`qurl/tests/`](../../qurl/README.md#tests).
