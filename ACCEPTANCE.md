# End-to-end acceptance before distance reuse

This record covers the parent snapshot efb19dd. See [the next milestone](PREDICTION.md) for current prediction timings and compatibility checks.

## Scope and identity

Tests ran on Linux x86-64 in a temporary cloud workspace using CPython
3.12.14, NumPy 2.3.5, Pillow 13.0.0 and an existing Chromium with Playwright
1.62.0. No model downloads or paid APIs. Runtime, tests and UCI sample in
commit a34156d are the tested versions. Later documentation and aggregate
cost records do not change the application. The first commit is a new import
of the exact source ZIP contents. No upstream Git history came with that ZIP.

The [source notices](NOTICE.md) record license boundaries and input SHA-256
digests. The original UCI archive was 591,292 bytes and matched its expected
digest. Rebuilding the included 32px data matched every uncompressed byte.
The two processed tables in the other archives also matched UCI. Their
8px representations use a different training population and never enter
the integrated classifier. The original dataset split is documented by
[UCI](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits-orig.names).
No private images or writer identifiers were added.

## Reference checks

- Original Inkbench CLI, acceptance recount, replay and Chromium test passed.
  The CLI and browser produced the documented ZIP hash
  `1209dbd55714f61210610f8ba854e9b452f8723599a069c66182a8fa378f8a23`.
  Against that exact ZIP, the integrated run reproduced the full audit
  except for the new empty constant-frame list, all retained IDs, both bank
  files, clean validation scores and all test predictions, nearest neighbors,
  confusion tables and paired changes for both controls.
- Original Holdfast reconstructed its seed 17, eight-center reference
  `0f4021e5316e7c583190a81eaece5e5f9d6cb23db3ac1753d00dd326bd1412f5`.
  Self-comparison passed with 1,733/1,797 correct and 1.016× paired time.
  Its prototype classifier and archive format differ. Only its MIT timing
  and decision logic were adapted. No accuracy comparison across training
  populations is warranted.
- Grain's README and file inventory established the missing code license.
  Its application was neither executed nor imported. No numerical
  equivalence to Grain is claimed.

## Integrated checks

The twenty automated unit, HTTP and CLI tests include malformed gzip,
duplicate JSON keys, invalid labels, group and crop leakage, constant
frames, missing classes, stale locks, unapproved reference, threshold
boundaries, malformed timing data, corrupt or truncated packages, output
collision and recovery. Synthetic inputs are test fixtures only.

A fresh Chromium profile rejected malformed JSON, accepted the included
file, inspected matches, persisted the validation lock across refresh and
evaluated the holdout. It reviewed 365 mask fixes in the new comparison and
450 tilt fixes in the old comparison, checked CSV and mobile layout,
downloaded a run and replayed it with the CLI. Two planted crop fixtures
both blocked on the reference pin. The CLI and browser matched on every
member except timings in gate.json and their digest in manifest.json.
The independent acceptance test recounted every prediction and checked
34 nearest neighbors per bank per view by direct integer distances.

The [recorded pair](evidence/integration.json) passed in both interfaces.
The CLI measured a 1.290× median ratio, the browser server 1.426×, on
17 alternating pairs of predictions per interface. These figures exclude
preprocessing, training, transport and rendering. The canonical run record
SHA-256 is `acbd5cd0f8b4e84d089ec462bd268309a16906b401b82bb8915938c8679a2622`.
The validation lock SHA-256 is
`c30e17294645aad6045cde9f9190882b9639dfb99c5e0e1e9a6a5e58bcad295b`.

## Complete CLI costs

[Raw observations](evidence/pipeline.json) come from five alternating
pairs of original and integrated processes. Each reads the real compressed
file, audits, trains, scores and exports a fresh ZIP twice. The integrated
CLI includes validation selection and timing in one run. Cold starts before
application import in a fresh interpreter, warm repeats in the same process.
Neither clears OS caches. Measurements exclude interpreter startup,
shutdown, user review, separate audit or validation invocations, replay,
browser and HTTP overhead. Peak memory is Linux process high-water RSS
across the two calls, so the warm reading also includes the cold call.
This was a shared cloud CPU with other test activity. With five observations
per cell, the nearest-rank p95 is the maximum. These are descriptive
measurements, unsuitable for a production latency guarantee.

| Pipeline | Cold p50 / p95 | Warm p50 / p95 | Peak RSS |
|---|---:|---:|---:|
| Original Inkbench | 9.83 / 10.94 s | 9.38 / 11.48 s | 77.82 MiB |
| Integrated | 9.54 / 13.28 s | 11.28 / 13.22 s | 82.15 MiB |

Nine of ten integrated cost runs passed. One warm run returned 1. The
classification results are deterministic for this sample and only the
latency check varies. This cost harness records exit statuses and package
digests but does not retain individual timing pairs from those ten runs.
The observed latency margin is unreliable. The full workflow has a higher
warm median, both p95s are higher, and peak RSS grew by about 4.3 MiB.
No systemwide speedup is established.

To reproduce, first follow the CLI steps in [README](README.md). Supply
the optional second argument to compare against the original seven-member
package. Use a trusted copy of the exact original source for cost profiling.

```sh
python -m tests.acceptance run.zip original.zip
python -m tests.pipeline_cost ../original/inkbench > costs.json
```
