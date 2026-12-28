# Exact distance reuse for masked digits

The pre-change browser replay blocked at **1.659×**. Its paired observations
are preserved in [the measurements](evidence/prediction.json) alongside the
new comparison. The policy, gate implementation, training, validation,
dataset, test views, bank ordering and tie rule remain fixed.

## What changed

A preliminary profile of the old predictor on clean 256-image windows
identified matrix multiplication and score construction as the main costs.
For Cover, median times across 17 post-warmup windows were about 11.58 ms
and 3.44 ms respectively, versus 1.16 ms for conversion and norms and
0.94 ms for argmin. These instrumented timings isolate operations and keep
intermediates alive. Use the uninstrumented gate below for decisions.

Cover adds 1,880 masked copies to the 5,640-row Rotation bank. The mask
changes just four of 64 pooled features (indices 27, 28, 35, 36).
The prediction function checks the first and last quarters of a bank
for paired rows that differ in at most four columns across the whole bank.
If this check fails, all distances are evaluated densely.

For a query q, original x and paired copy y, the difference in squared
distance is the sum of (y − x)(y + x − 2q) over changed cells. Reusing
the original score avoids repeating 60 identical products per paired
row. The predictor computes the shared score matrix in place and reduces
norms without materializing a squared bank. It checks the bank and computes
all correction terms inside every timed call. It stores no queries or
previous results. Both reference and candidate use this same predictor.

Feature sums lie in 0–4,080. All terms are exactly representable integers
in float64. Equal scores preserve the earlier row. There are no probability
outputs. Tolerance is zero for labels, nearest rows, byte-serialized models,
validation predictions and the complete run record. Tests also compare to
a direct integer oracle, including extreme inputs, ties and dense fallback.

## Same-CPU comparison

Each version ran ten times in fresh processes pinned to logical CPU 2 on
the same shared AMD EPYC 9V74 cloud VM. Version order alternated by round.
Every round ran the unchanged three warmups and 17 alternating paired
predictions over the same clean windows. The 1.50× criterion applies to
the median of paired Cover/Rotation times in each run. All ten runs are
reported, including the pre-change failure. The table uses the median and
range of these ten ratios. Batch percentiles pool 170 timings per model
and version. The p95 uses nearest rank.

| Version | Passed | Median ratio | Range | Cover p50 / p95 | Rotation p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Previous | 9/10 | 1.381× | 1.239–1.512× | 13.74 / 20.10 ms | 9.70 / 15.13 ms |
| Distance reuse | 10/10 | 1.188× | 1.073–1.379× | 10.88 / 18.04 ms | 9.01 / 15.62 ms |

Cover batch p50 fell 20.8%. Rotation p95 increased slightly. These numbers
measure prediction on pooled inputs only. They exclude import, audit, fit,
pooling, export, UI and replay overhead. No new full-workflow speed or
memory claim follows. The old [pipeline costs](ACCEPTANCE.md) apply to the
previous snapshot. Host contention can still cause a future block.

## Reproduction

Follow README to create a new run ZIP and replay it. Earlier run ZIPs
require their matching source because the engine hashes changed.
To compare versions, use the trusted parent checkout at efb19dd and a
fresh package from the optimized source. Choose an available logical CPU
and keep it fixed. The script checks the gate hash in both trees and the
pinned model and run hashes before timing.

```sh
taskset -c 2 python -m tests.prediction_cost ../previous run.zip > measurements.json
```

The benchmarking script reports timings for a previously verified
evaluation. Use the actual run and replay commands for release decisions.

## End-to-end verification

All 22 tests passed. Fresh runs on the same pinned CPU passed the fixed
gate on the CLI (1.181×), CLI replay (1.170×), Chromium server (1.166×)
and browser export replay (1.208×). The Chromium workflow included corrupt
input recovery, validation, holdout error review, export and correctly
blocked crop fixtures. The old lock matched without alteration. Both
exports matched every deterministic data, audit, model and run member of
the pre-change CLI ZIP recorded in evidence/integration.json. Only the
timing record and manifest differ, including the changed engine hash.
The archived measurements include both fresh packages' hashes. Accuracy
remains 1,742 clean, 1,733 at 12°, 1,736 at 24° and 1,719 masked out of
1,797 in each condition. The earlier failed replay remains a failed
observation. Passing this experiment does not confer publication approval.
