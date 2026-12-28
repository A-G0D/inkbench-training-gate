# Evaluating asymmetric crop detection

These measurements describe the first region matcher at c2bb6fb. The new [large-trim evaluation](LARGE_TRIMS.md) includes its own independent comparison and replays these earlier tests.

The original 14-window search missed all 100 validation images cropped to the half-open box (1,4,27,30) and resized to 32 × 32 with Lanczos. The extended search recovered 98. That known regression motivated this work and is excluded from the fresh evaluation.

## Frozen comparison

[The workload](tests/frozen_crops.py) fixes the source manifest digest, seed 173429, source order, crops and resize filters. The SHA-256 of pixels and ground truth was fixed before implementing the new matcher.

```text
86f5a9e2a964b8cf81255004d0d8a8525dfca12028399f60ac9d31a19baa8bba
```

All validation rows after the first 100 form an 846-image gallery. Each of 600 distinct randomly selected gallery parents yields one query. Each query has one known parent and 845 other-row distractors from the same collection, including other examples of the same digit. Matching sees the concatenated 1,446 images without labels or parent IDs. Only gallery-to-query edges enter the confusion counts. True positives link a query to its own source row. Other rows count as negatives even if visually similar. No training or official test rows enter this comparison. No generated query enters the official model experiment.

| 100 queries per group | Original recovered | Extended recovered |
|---|---:|---:|
| Shifted square, Lanczos | 6 | 91 |
| Corner anchored, Lanczos | 0 | 90 |
| Rectangular, two-pixel side difference | 3 | 91 |
| Shifted square, bilinear | 7 | 88 |
| Outside supported size, 20–23 px | 0 | 0 |
| Centered three-pixel inset control | 100 | 100 |
| **Total** | **116/600** | **460/600** |

Except for the last two groups, crops use sides of 24–30 px. Off-center positions exclude the known failing box. The shifted groups may happen to coincide with an original window. All resizing uses Lanczos unless stated. The original and extended methods gave 0 false positives in 507,000 distractor comparisons, for observed precision of 116/116 and 460/460. Precision is undefined in groups with no detections. Overall recall rose from 19.33% to 76.67%. These are controlled transformations with a specific positive rate. They do not bound false positives on other imagery.

## Method and limits

Keep every original match, including its precedence rules. On 32 × 32 inputs index the four 8 × 8 quadrants of each central 16 × 16 square, thresholding at 128. Each quadrant has its own exact 64-bit key. Discard keys with fewer than four pixels of either polarity and buckets shared by more than eight frames.

For a frame with intermediate gray levels, test 650 integer placements of 17 crop shapes. Both sides range from 24 through 30 pixels with difference zero or two. Each placement keeps the source center. Map those 256 central pixel centers to nearest query coordinates. Require at least two matching quadrant keys at the same source and placement. Keep at most 24 proposals per query by vote count, source order and position. Re-render with Lanczos, bilinear and bicubic, accepting a mean absolute pixel error at most 3 on a 0–255 scale. Pick the least-error match per new pair. This benchmark sent 818 proposals to verification and added 344 edges.

Exported audit records include the source ID, half-open pixel box, winning resize filter, mean absolute error, vote count and quarantine decision. The UI shows the selected source outline and reconstructed image. Existing group links and split priority remain in force. The official 32px UCI images are binary, so the added verification pass has no queries there. Identical training IDs, fitted parameter bytes and test predictions were checked against the previous run.

The added search skips binary-only queries and 8px or 16px inputs. Corners can be uninformative, frequent keys are dropped and shortlists can miss real matches. Unsupported sizes, unknown resampling filters and damaged pixels remain failure modes. The 20–23px group failed completely. A clean report cannot establish that a dataset is free of leakage.

## Resource cost

Run `python -m tests.benchmark` on Linux with the pinned dependencies. Compare with [the raw measurements](evidence/crops.json). Each latency observation uses a fresh process, alternating the order of the two methods over three trials. Time includes descriptors, indexing and search. It excludes imports, query generation, scoring, training and network or browser time.

| Workload of 1,446 images | Original | Extended |
|---|---:|---:|
| Median wall time | 1.483 s | 2.326 s |
| Peak traced matcher allocations | 2.87 MiB | 5.01 MiB |
| Median process peak RSS | 73.48 MiB | 73.22 MiB |

The measured time cost was about 57%. An independent untimed tracemalloc run for each method found about 2.15 MiB more peak traced allocations. Tracing excludes some native memory. Dataset preparation had already set the process high-water mark in every run. The small RSS difference therefore gives no evidence of reduced memory. Timings and memory vary by machine.
