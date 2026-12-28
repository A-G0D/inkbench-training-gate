# Fixed evaluation protocol

The historical Inkbench test scores are known. Freeze these rules before
evaluating the new models. No manual fallback to a different winner after
testing. The comparison is exploratory on the same public handwriting,
independent of training by writer according to the [UCI split notes](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits-orig.names).
It is not a blind evaluation on newly collected data.

1. Preserve the Inkbench overlap audit, quarantine and priority ordering.
   Require a validation partition for selection. Preserve the two original
   controls. Only kept training images may produce training copies.
2. Compare plain, expanded (±18°), shield (±18° with a centered 6px square
   erased on every fourth rotated copy per angle, staggered) and cover
   (expanded plus one 6px center erasure on the unrotated image). Four times
   the kept training count is the hard vector limit. The test mask is 8px.
3. Evaluate the four original views on validation. Require clean accuracy
   within one point of plain. Maximize summed correct across the three stress
   views, then clean correct, then fewer vectors, then declaration order.
   Freeze the winner and all model digests before scoring test images.
4. Score plain, expanded and the winner on identical clean, tilt12, tilt24
   and mask test rows. Compare the winner against the original expanded
   model pinned by its byte digest on the approved UCI manifest. Require
   at least 94% clean, at most one point of clean loss, at most five points of
   clean recall loss per class, no aggregate stress loss and at most one
   point of loss on each stress view. Other manifests cannot pass this
   reference gate. A pass does not authorize publication.
5. Require a median paired latency ratio at most 1.50. Use 17 alternating
   order pairs of warm CPU predictions over the same 256 clean examples
   per pair after three warmups. Time the full predict function on pooled
   vectors, excluding image preparation, training and I/O. Use all examples
   for smaller batches. Remeasure on replay. Historical timings alone must
   never authorize a pass.
