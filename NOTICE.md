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
