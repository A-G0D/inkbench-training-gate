# Origins and permissions

**Data**. E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the dataset record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) and optdigits-orig.names in the original archive. We retain tra, cv and windep in order, omit wdep, convert 0/1 to 0/255 and package as gzip JSON. Runs flag or exclude related records and add transformed views, model features, predictions and measurements. No endorsement implied.

**Audit benchmark only**. The optional large-trim benchmark reads optdigits-orig.wdep from the same verified UCI archive under the same CC BY 4.0 terms. It converts binary pixels to grayscale and creates synthetic square crops. The partition and generated images are excluded from the distributed classifier data and from model fitting. Only aggregate measurements and reproduction code are included.

**Original application source**. The [MIT license](LICENSE) covers the Inkbench-written Python modules, web UI, tests, tools and original documentation in this revision. These components were written in this project, beginning with the five commits through a1e0d5c and continuing with the region and large-trim search milestones. The data, generated experiment files and separately licensed components below are excluded from this grant.

**Framecheck**. The descriptor and search functions in inkbench/framecheck.py come from Framecheck, copyright (c) 2026 Framecheck contributors, under the [included MIT license](notices/Framecheck-MIT.txt). This excerpt omits geometry and annotation logic, changes imports and the header, and uses a narrower radius at the call site. Preserve the original notice with the excerpt. The region matcher is new Inkbench code.

Stroke and Visionbench document data licenses but their reviewed source ZIPs contain no grant for reuse of application code. No code, interface assets, reports or weights from either are redistributed. This implementation independently uses the UCI partitions and the documented vb-1 interchange format. It does not load either application's run files. NumPy and Pillow are installed separately under their own terms (BSD-3-Clause and MIT-CMU for the respective main projects). No dependency binaries are bundled.

## Reviewed source fingerprints (SHA-256)

- framecheck-crop-source.zip — 38a16d4f8e653c5a478e83bdff108316563a8f7f203c53075d354a93babf2694
- Stroke-source.zip — 919566d8a2d6ec6032b1fb3cf5350a48dcbfbe775d361f14bd903f48a2ce1228
- visionbench-source.zip — 1116a120ca58f931baff350010c13fc14e19448aac5686f3f823f5f1b47182de
- UCI 80 original ZIP — 0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0

## Validation and gate integration

This revision starts from the MIT Inkbench large-trims snapshot. The original
Framecheck license is retained. New application code, tests and documentation
were generated with OpenAI Codex (AI) and follow the project MIT terms. The
timing loop and policy checks in inkbench/gate.py adapt Holdfast's MIT gate
to Inkbench's pooled 1-NN, fixed reference and multiple stress views.
[Holdfast license](notices/Holdfast-MIT.txt) and
[original notice](notices/Holdfast-NOTICE.txt) are retained. That notice
describes upstream data files. No Holdfast data, models or reports are bundled.

Grain's README explicitly gives no public distribution license for code.
Only the idea of comparing augmentation under a training budget informed this
independent implementation. No Grain source, UI, reports, tests, weights,
documentation or data files are included. The UCI data in this tree came from
Inkbench and was checked against the original archive. Additional changes
include partial occlusions, combined transforms and validation selection.
Preserve the CC BY credit and describe modifications when sharing derived data.

Reviewed input archive SHA-256 values

- Inkbench-large-trims-source.zip — 6b71f45566973d667fb3ffb9b18827fc6b9336b0dc8a8381b3a6890decc72b07
- Grain-source(1).zip — 52e281b9116dec111a3de885ec18bfbab8038b217ecc77e31527ee2ad458836d
- Holdfast-source.zip — 3c9a372987f8c7086f0fa07b16574ccd05c184731139531d7282085787e4a722
