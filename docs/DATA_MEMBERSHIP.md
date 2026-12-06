# Fixed dataset membership (2026-12-05)

For all new benchmark runs, once a dataset and its splits are selected:

* Traverse every selected training sample once per formal epoch.
* Shuffle training only; do not balance classes or sample with replacement.
* Use the already selected positive patches for the 224 track.
* Do not apply another foreground-area threshold, or silently drop empty masks.
* Record anomalous masks and actual counts. Pairing/corruption/size errors must
  be reported rather than repaired by silently excluding samples.
* Smoke subsets are explicitly identified diagnostics, never formal results.

Area thresholds in the released MONAI/RWKV and SAM-family training entries
are disabled: nonzero thresholds are rejected. Empty or edge-touching masks
are retained in 224 loaders. APRIL/Mamba loaders use natural shuffle and keep
the final batch. The new ResNet binary route retains original BN and uses
physical batch 4, accumulation 1; a singleton tail is redistributed as 3+2.
Existing historical sources/results are preserved, not relabeled as following
this policy. A complete retrospective claim requires each run's retained count.

This is a training-membership change, not a retrospective metric rewrite.
Historical GT-nonempty evaluation conventions are documented in their existing
evaluators; they are not evidence of dropping images from the training loader.
`experiments/legacy_resnet/historical/` is an immutable provenance archive,
not the default training route. Use `tools/train.py` for the released routes.

For the 2026-12-05 new ResNet experiment, Size_512 training contains 16131 pairs,
including 8 with fewer than 100 foreground pixels; all 16131 are retained.
The previous 100-pixel loader default would have removed these eight.
