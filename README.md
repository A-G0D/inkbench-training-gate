# Inkbench

Does training with partial occlusion protect handwritten digits from a center
mask without sacrificing accuracy or exceeding the prediction budget? Audit
the split, compare four training recipes on validation, evaluate the locked
choice on held-out writers and export a reproducible decision.

The app runs locally on CPU with the attributed UCI sample. It needs no
credentials, external service, GPU or runtime network. See [origins and
licenses](NOTICE.md) and the [fixed protocol](PROTOCOL.md). This is a
research exercise. A passing gate does not grant publication approval.

The [prediction optimization](PREDICTION.md) reuses exact distances for
paired masked copies. It preserves the models and the complete deterministic
evaluation record. See [measurements](evidence/prediction.json) for prior
blocks and repeated same-CPU comparisons.

## Run the browser workflow

Use CPython 3.12 from the extracted root. Tested with 3.12.14 on Linux x86-64.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m inkbench serve
```

Open [the loopback app](http://127.0.0.1:8765).

1. **Audit sample** or import data/optdigits.json.gz. Check the 84
   cross-split links, exclusions and class balance. Inspect both sides of a
   suspected crop. Test labels are hidden in pair review.
2. **Quarantine & train** fits the candidate banks. Check each validation
   score and vector count. Only retained training rows produce copies.
   Cover wins on 2,736 correct stress predictions out of 2,796 across three
   views of the same 932 images. Its clean validation count is 920/932.
3. **Evaluate holdout** rebuilds the selection and checks its exact lock
   before scoring the 1,797 test images. Inspect the decision, timing and
   failure codes. Select Center mask and Fixed by second model to see
   365 fixes. Lost by second model shows 18 losses. Inspect a confusion
   cell to trace retrieved training pixels, rotation and mask. Switch to
   Plain vs Rotation to recover the original comparison.
4. **Export run** saves the entire evidence package even when a cell is
   selected. The CSV contains only the selected slice. Keep it with the
   credited archive. Replay a downloaded ZIP with the CLI below.

Use one tab. The session survives refresh and allows one holdout evaluation
per import. A successful import replaces it. Invalid input leaves the prior
session intact. Stopping the server discards state. The app has no login,
multi-user isolation, encryption, durable storage or public deployment
support. Use only trusted, non-personal public data with verified rights.
Exports include all original metadata and pixels, even quarantined rows.

## Run the CLI workflow

```sh
python -m inkbench audit > audit.json
python -m inkbench validate --quarantine -o lock.json
python -m inkbench run --quarantine --lock lock.json -o run.zip
python -m inkbench replay run.zip
```

Inspect audit findings before acknowledging quarantine. Supply a custom
manifest immediately after audit, validate or run. With no external lock,
run performs validation and locks the winner internally in the same call.
Output files must be new. An explicit lock must exactly match the rebuilt
validation record including row order, audit digest, recipes, model hashes,
scores and predictions. Any difference stops evaluation.

For run and replay, **0** means the current measured gate passed, **1**
means a completed evaluation was blocked and **2** indicates invalid input
or an operational error. Treat any other abnormal exit as incomplete.
Only run and replay give gate verdicts. Audit returns 1 for blocking
findings. Validate requires a validation partition. A blocked run still
exports evidence. Check the final JSON line for the current decision.
Other datasets fail the reference pin. Legacy vb-1 retains two-control
evaluation only and always blocks with validation.missing.

## Inputs

Use **Choose file** for a JSON document or gzip JSON. To adapt a sample, decompress data/optdigits.json.gz. The input and the canonical document each have a 14,000,000-byte limit. Each split needs the same two or more digits. Up to 5,000 training and 2,000 each validation and test rows, subject to total size. Validation is required for ink-1. No validation set is synthesized for vb-1.

| Field | Meaning |
|---|---|
| schema and side | ink-1 with 32, or Visionbench vb-1 with 8 or 16 |
| name, source, credit, split | Nonempty printable strings, at most 48, 300, 450 and 220 characters. Include changes and holdout design. |
| license | CC-BY-4.0 or CC0-1.0. Declaration checked, rights not inferred. |
| train, test, val | Ordered arrays of [digit, hex] pairs. Omit val for vb-1. Integer 0–9, then one lowercase hex byte per pixel, row-major, bright ink on black. |
| groups | Optional only for ink-1. Object mapping IDs like train/4 to a shared capture or writer string of 1–64 printable characters. |

Indices are zero-based within each split. A dataset ID hashes compact, sorted, ASCII-escaped JSON including all rows, attribution and ordering. The vb-1 adapter consumes the documented input structure. It has its own QA policy and cannot read Visionbench jobs, reports or caches. No conversion of detection boxes, polygons, arbitrary image ZIPs or Stroke reports is supported.

## Measurement protocol

1. Framecheck computes a 64-bit low-frequency perceptual hash. Compare each whole frame against other whole frames and both directions of 14 partial views for images at least 32 px wide and tall. Keep whole-frame matches first, otherwise the closest window. The search uses radius 2 for these low-detail glyphs, tighter than the original default 6. Exact equality uses decoded pixel arrays. For 32px images an additional bounded [region search](CROPS.md) verifies interpolated candidates against the original pixels. A common group links each member to the last member in split order. Large repetition and candidate counts are bounded.
2. For each cross-split edge exclude the lower-priority endpoint, preserving test over validation over training. Keep all decisions, even if an endpoint is excluded elsewhere. Same-split similarities remain advisory. This conservative rule may remove independent examples. The audit uses test pixels for overlap checks. Test labels never fit weights or select settings. The original UCI split is writer-independent according to UCI. No per-writer IDs are available to confirm it. Audit cannot certify independence.
3. Constant images, conflicting labels on identical same-split pixels and
   missing classes after quarantine block fitting. Audit rules are identical
   across models. Original and transformed images are represented by 8 × 8
   block sums. Predict by minimum squared Euclidean distance with ties broken
   in copy then source order. Bilinear rotation uses black fill without
   expansion.
4. [Selection and gate](PROTOCOL.md) fix the controls, augmentation budget,
   order of tie breaks and thresholds. Tilt views rotate even rows positively
   and odd rows negatively. The mask zeroes a centered square one quarter of
   image width. The validation and test transformations are the same. Each
   stress condition shares its underlying images with clean and the other
   conditions.

## Held-out results

The original, validation and writer-independent UCI partitions were rebuilt
from the verified archive. Quarantine removed 54 of 1,934 training and 14 of
946 validation rows. All test rows remained. Accuracy below uses 1,797
images per row. The last two columns compare Cover with Rotation.

| View | Plain | Rotation | Cover | Fixed | Lost |
|---|---:|---:|---:|---:|---:|
| Clean | 1,743 | 1,744 | 1,742 | 3 | 5 |
| Tilt ±12° | 1,672 | 1,735 | 1,733 | 0 | 2 |
| Tilt ±24° | 1,297 | 1,736 | 1,736 | 0 | 0 |
| Center mask | 1,405 | 1,372 | 1,719 | 365 | 18 |

Clean accuracy fell from 97.05% to 96.94%. The stress mean rose from
89.83% to 96.23%, driven by a synthetic center mask closely related to the
training transform. There was no tilt gain. This test cannot establish
general occlusion robustness, improvement on other tasks or performance
on fresh users. UCI describes 13 held-out writers and 30 development writers.
There are no per-writer IDs in the supplied data for independent verification.
Historical test performance was already known. Repeated replay adds timing
observations, never new independent test images.

[Acceptance evidence](evidence/integration.json) contains predictions
recounted as totals, validation scores, paired effects, run hashes and both
sets of raw timings. See [acceptance and cost](ACCEPTANCE.md) for the
full workflow comparison. The older evidence/acceptance.json, [crop
benchmark](CROPS.md) and [large trim benchmark](LARGE_TRIMS.md) describe
the inherited controls. Generate the QA-only large crop with
`python -m tests.region_fixture review.json --large`. Import it separately
and choose Large trims. The fixture is made from validation data and must
fail the reference gate.

## Verify a package

An ink-pack-2 ZIP contains dataset.json, DATA.txt, audit.json, run.json,
gate.json, manifest.json, plain.u16, expanded.u16 and the selected bank if
distinct. The validation record in run.json includes every candidate.
Only the controls and winner are scored on test. Their model files contain
little-endian uint16 rows with a label and 64 block sums. Divide the nearest
index by the number of kept training rows for the copy index. The remainder
indexes the train ID list. Model copies specify rotation and mask placement.

Replay bounds input, re-audits the data, redoes selection and predictions,
recomputes the recorded verdict from the archived timing pairs and compares
the whole canonical ZIP including engine and dependency digests. It then
measures a **fresh** decision. Run and browser ZIP hashes differ because
timings are observations. Unsigned files cannot prove who ran a benchmark
or whether historical timings are authentic. Never approve from an archived
verdict alone. Use the same source, Python, NumPy, Pillow and zlib for exact
replay. Old seven-member packages need the original snapshot.

```sh
python -m unittest discover -v
python -m tests.acceptance run.zip
python tests/browser.py run.zip
```

The browser test uses separately installed Playwright (tested with 1.62.0)
and an existing Chromium. Set CHROMIUM to the executable if needed. Set
INK_PYTHON to the lab interpreter if running the test driver elsewhere.
The optional [UCI original archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)
and GNU gzip with Unix compress support allow rebuilding with
`python tools/prepare.py uci.zip rebuilt.json.gz`. The canonical manifest
SHA-256 is 74af731d872ae7e6343e4c7b2d4035803061d4a6dcc1129140fbeb2136a968bc.
