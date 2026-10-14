# Superseded v1 pilot

Frozen source: `9905b49`; archive SHA-256
`086bd0e5e109a99ea27874f5f7930a5e131d0be3d2b2ec87903f290bdc5fc96f`.
Review found assigned-map-only support and an affine reference proposal whose
importance-weight second moment can diverge. Exact integrals remain well defined,
but the v1 finite-sample ESS/SE gate cannot establish their accuracy.

The [archive](phase3-superseded-v1-results.tar.gz) preserves completed results,
partial checkpoints, calibration, execution manifests and the A100 replica. Of
126 planned validation/primary/sensitivity records, 62 completed, 24 were interrupted
and 40 had not started when the remaining jobs were stopped. The
[cancellation manifest](superseded-proposal-v1.json) records that decision and the
owned isolated processes. No numerical source in the frozen directory was mutated.
These are historical development results, not the accepted corrected evaluation.

The new proper-prior proposal is in `9e35d2e`, and the corrected evaluation is frozen
at `f32b71a` with disjoint validation seeds 1300–1305 and final seeds 1400–1405.
The [independent remediation review](../../phase-3-review/proper-prior-remediation-review.md)
retains the old tail failure and validates the corrected density and weight bound.
The earlier docstring-only AST qualification applies to `1dff8b4`; it does not
describe the subsequent numerical proposal correction.
