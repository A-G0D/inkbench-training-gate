# Large trims on 32px digit images

This milestone targets square crops that discard 9–12 pixels in total on each axis, leaving a 20–23px square resized back to 32px. The earlier region matcher covered sides 24–30px. The fallback leaves its matches intact.

## Independent comparison

The workload was frozen before implementing the fallback. Its SHA-256 covers serialized uploads, gallery IDs and ground truth, including the latency batches.

```text
7ae140aa89eda6244ead1ef29c3cac23f4a5ef9a7f203823aa7b96d1d39b8b25
```

The optional benchmark uses all 943 original 32px UCI wdep bitmaps. They are distinct from one another and have zero exact pixel overlap with the shipped 32px training, validation and writer-independent test partitions. This writer-dependent collection was excluded from earlier 32px crop experiments. It can share writers with training and contributes to UCI's separate 8px dataset. Independence here means fresh image rows and transformations for 32px retrieval, with no claim about new writers.

Seed 614309 selects 800 distinct source rows. Sample integer positions uniformly within each permitted square size, cycling Lanczos, bicubic and bilinear interpolation. Every query has one source among 943 gallery images and 942 same-collection distractors. Matchers see only the image manifest. Ground truth is used after receiving the audit. Only query-to-gallery links count. The full QA request uses the schema's train and val fields for the gallery and test for transformed queries. These assignments exist solely for the audit endpoint. No fitting is performed on these requests.

| Retained side | Queries | Previous matches | Current matches |
|---|---:|---:|---:|
| 20px | 160 | 0 | 96 |
| 21px | 160 | 0 | 67 |
| 22px | 160 | 0 | 60 |
| 23px | 160 | 0 | 49 |
| **Target subtotal** | **640** | **0** | **272** |
| 19px negative boundary | 80 | 0 | 0 |
| 26px in-range control | 80 | 73 | 73 |
| **All** | **800** | **73** | **345** |

Target recall rose from 0% to 42.5%. Target precision was undefined previously and 272/272 now. Across all sizes, observed precision was 73/73 and 345/345. Neither matcher produced a false positive among 753,600 distractor comparisons. This single controlled corpus cannot establish field precision. All 80 queries with 19px sides still failed.

## Cost and shipping decision

The predefined gate required higher target recovery, preservation of existing detections, no additional false matches and at most 25% higher p95 import latency. The [recorded run](evidence/large-trims.json) passed.

| Loopback API, same machine | Previous | Current |
|---|---:|---:|
| Median, 40 paired imports | 183.9 ms | 179.6 ms |
| p95, 40 paired imports | 251.5 ms | 264.8 ms |
| One full 1,743-image import | 2.794 s | 3.669 s |

Measured on Linux with CPython 3.12.14 and the pinned dependencies. Each server first processed the full request. Forty smaller requests per version then alternated order. Each contained 96 gallery rows and 20 distinct queries, including 16 targets. Gallery rows can recur across batches. End-to-end timing starts immediately before opening the HTTP request and ends after decoding the full JSON response. This includes loopback transfer, validation, matching, split auditing and serialization. It excludes startup, generating fixtures, rendering the browser and model fitting. P95 uses the 38th sorted time of 40, up 5.3%. The single full request was 31.3% slower. It is a scale check, not a percentile. Timing noise limits inference from small differences.

## Bounded fallback

Only intermediate-gray queries without a prior quadrant match are considered. Sources must be binary. Across 534 possible integer placements, the central 8 × 8 source patch survives even at the largest translation. Threshold nearest inverse samples and use this 64-bit pattern to propose sources. Ignore constant anchors and buckets with more than eight sources. Check up to twelve proposals per query in size, row, column and source order. Require a pixel-exact forward render with one of the three resize filters. Earlier whole-frame and crop matches are never overwritten.

The cap was reached for 559 of 731 eligible queries. Common central patterns and the fixed search order can crowd out valid matches. The fallback does not cover rectangles, binary-only queries, changed brightness or lossy recompression in general. A missing match cannot certify independence. The browser and exported audit record cap counts, crop boxes, source IDs and verified filters.

[Replay of the earlier tests](evidence/trim-retention.json) preserved all 460 previous detections on the frozen 600-query suite and added 61 of its 100 large trims, with zero false matches. The separate (1,4,27,30) asymmetric regression stayed at 98/100. The official recognition manifest, exclusions, fitted bytes and every prediction remained identical to c2bb6fb.

## Reproduce

Use the clean environment in README.md, the verified UCI archive in NOTICE.md and the trusted previous source tree. With the supplied Git bundle cloned locally, run from its root. Use fresh output paths and leave Python assertions enabled.

```sh
git worktree add --detach ../regions-base c2bb6fb0e04d66f9f58c64fe68d6d5999a076d4a
python -m tests.trim_inputs uci.zip
python -m tests.trim_benchmark uci.zip ../regions-base > measured.json
python -m tests.trim_retention > retention.json
python -m unittest -v
```

The benchmark starts both source trees as local servers. Use only audited code. The prior dataset module is checked against its recorded digest. Wall times and the latency gate can vary across runs.
