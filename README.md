# Inkbench

A local lab for one question. Does adding rotated handwriting to a training set prevent recognition mistakes on unseen writers, and what does it cost on other images?

Import labeled grayscale digits, inspect whole-frame and crop links, quarantine overlap, fit two fixed nearest-neighbor classifiers, compare predictions on a common holdout and export the complete experiment. No credentials, build service, runtime network access or GPU needed. See [permissions and attribution](NOTICE.md) before redistribution.

## Review a large trim

This revision adds a [bounded fallback for square crops retaining 20–23 pixels](LARGE_TRIMS.md). On an independent 32px UCI audit set it recovered 272/640 targeted crops with no additional false matches. The previous 98/100 result applies only to the fixed asymmetric regression. No new crop queries enter the official digit recognition run.

After installation, run `python -m tests.region_fixture large.json --large` and import large.json. Choose **Large trims** to inspect the 20px corner crop, compare the third tile to the candidate, and check the quarantine decision. The example is a validation-only UI exercise. Export it separately from the official experiment.

## Review an asymmetric crop

The earlier [region search evaluation](CROPS.md) compares the previous matcher and this revision on frozen validation queries. The official UCI files are binary and contain no interpolated query pixels. To inspect a real match in the browser, run the following from the installed project and import the resulting file using **Choose file**.

```sh
python -m tests.region_fixture review.json
```

Select **Region search**. The third tile reconstructs the proposed crop of val/0. The match excludes train/30. Export and replay this example separately from the UCI experiment. It uses only validation images and exercises the UI. Its recognition scores have no benchmark meaning.

## Start

Tested on Linux x86-64 with CPython 3.12.14. Run from the extracted folder.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m inkbench serve
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). Choose **Audit sample**. The first cross-split crop link shows train/40 and test/514. Review the lime crop outline and class counts. Choose **Quarantine & train**, then **Tilt ±24°**. Select an orange confusion cell, or choose **Fixed by augmentation** and page through the 450 cases. Check **Center mask → Lost to augmentation** for the reverse effect. Each case shows the source, the perturbed input and both retrieved training images. **New errors** selects mistakes that the active model got right on clean images.

**Export run** saves the complete run even if a cell is selected. **Save selection as CSV** saves the current slice only. The CSV contains identifiers and predictions. Keep it with the credited package. The server keeps one session in memory across refreshes. Importing another file or stopping the process discards that session. Use one tab and a private machine. No login, multi-user isolation, encryption, durable storage or public deployment support. No uploads leave the loopback server. Use trusted, non-personal, authorized public data only. Exports include all supplied metadata and pixels, including quarantined rows.

## Command line

```sh
python -m inkbench audit > audit.json
python -m inkbench run --quarantine -o run.zip
python -m inkbench replay run.zip
python -m unittest -v
python -m tests.acceptance run.zip
```

Supply an alternative manifest immediately after audit or run. The audit command prints full JSON and returns nonzero for blocking findings. Review exclusions before passing --quarantine. All cross-split links require that acknowledgement. A lost class or contradictory same-split exact labels block fitting even with acknowledgement. The output path must be unused. Replay re-audits, refits, scores and checks every member byte for byte, including engine digests and NumPy/Pillow versions. A match checks reproducibility, not authorship. Use the source and pinned versions from the same release. Different zlib versions may change the outer ZIP.

For the optional web acceptance test install Python Playwright separately and use an existing Chromium. No browser comes with this distribution. Tested with Playwright 1.62.0. Set CHROMIUM to the executable if needed. Set INK_PYTHON to the lab interpreter if the test driver runs in another environment.

```sh
python tests/browser.py run.zip
```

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
3. Each classifier learns by storing the kept training labels and 8 × 8 block sums. The augmented model appends bilinear rotations at −18° and +18° with black fill and no expansion. Squared Euclidean nearest neighbor, first minimum in angle then source order. Validation measures clean performance only. No test-driven tuning or random sampling.
4. Score the same ordered test rows on clean inputs, ±12° and ±24° bilinear rotations (positive on even indices, negative on odd), and a black center square one quarter of the image width. Gains and losses are paired counts. These artificial shifts can obscure class evidence. They do not measure general field robustness or provide additional independent samples.
5. Each ZIP includes dataset.json, audit.json, run.json, plain.u16, expanded.u16, DATA.txt and manifest.json. Each model is a row-major little-endian unsigned 16-bit matrix with one label column then 64 sums. Divide the nearest index by the kept training count for angle index and use the remainder for the training ID. The manifest binds file contents and engine sources. No pickle loading.

## Held-out results

The acceptance criterion was to process the licensed sample from both interfaces, detect a planted crop without losing any of 1,797 test rows, inspect errors, produce identical downloads and replay all seven members in a fresh process. [Machine-readable checks](evidence/acceptance.json) include independent recounts and crop tests. The acceptance script also checks 34 sampled neighbors per model per condition by direct integer distances.

Of 145 candidate links, 84 crossed splits (54 crop, 30 whole). There were no exact duplicates. Quarantine removed 54 of 1,934 training rows and 14 of 946 validation rows. Fitting used 1,880 images or 5,640 vectors with augmentation. Clean validation scores were 919/932 and 921/932.

| Test condition | Baseline correct | Augmented correct | Fixed | Lost |
|---|---:|---:|---:|---:|
| Clean | 1,743 (96.99%) | 1,744 (97.05%) | 8 | 7 |
| Tilt ±12° | 1,672 (93.04%) | 1,735 (96.55%) | 98 | 35 |
| Tilt ±24° | 1,297 (72.18%) | 1,736 (96.61%) | 450 | 11 |
| Center mask | 1,405 (78.19%) | 1,372 (76.35%) | 18 | 51 |

The clean change is one net image. At ±24° the augmented bank gained 439 net correct predictions, but it lost 33 under occlusion. Each percentage uses all 1,797 test images.

**Crop limits.** On the first 100 original validation rows, whole-image hashes recovered 0/100 center crops with three pixels trimmed per edge. The window bank recovered 100/100. For an asymmetric box (1,4,27,30), both original searches recovered 0/100. The additional four-region search recovered 98/100 and kept the centered result at 100/100. All crops were resized with Lanczos. No method matched any of 9,900 other-row comparisons per condition. These are regression checks. See [the fresh evaluation](CROPS.md) for a separate test. Natural matches have no duplicate ground truth. The small-format adapter skips crop checks entirely.

## Rebuild and source checks

The [UCI archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) is only needed to regenerate the data. Save as uci.zip and use GNU gzip with Unix compress support.

```sh
python tools/prepare.py uci.zip rebuilt.json.gz
python -m inkbench audit rebuilt.json.gz
```

The canonical dataset SHA-256 is 74af731d872ae7e6343e4c7b2d4035803061d4a6dcc1129140fbeb2136a968bc. The tested run ZIP SHA-256 is 1209dbd55714f61210610f8ba854e9b452f8723599a069c66182a8fa378f8a23.

If you have all three original source archives listed in NOTICE.md and uci.zip together, run `python -m tests.sources DIRECTORY`. The optional check reads the archives without executing their code. It verifies the Framecheck excerpt and license, compares the decompressed UCI partitions with Stroke's three pinned hashes, verifies every Visionbench Optdigits row against UCI block counts, then fits and replays that exact vb-1 manifest (SHA-256 373ed5dc6e183908ce0370ec3f522a4f399ef00f087e652b835d9514e28bab54).

The separate 8 × 8 run kept 3,794 of 3,823 training rows and all 1,797 tests. Clean performance was 1,759 vs 1,760 correct. At ±24° it was 1,245 vs 1,732. These are fresh Inkbench results on different training data and geometry. They should not be used to rank the original applications.

Use revision a1e0d5c for the initial package and c2bb6fb for the previous region search package. The replay hash includes the audit code and intentionally changes with this milestone.
