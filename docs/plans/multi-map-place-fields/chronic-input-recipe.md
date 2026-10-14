# Chronic recording input recipe

Use one registered neuron-ID axis and one physical basis throughout the training and
evaluation visits. Registration and geometry alignment happen upstream. Record match
confidence, quality exclusions and threshold selection. An absent or uncertain match
has a False observation mask, never an observed zero count. Repeat the analysis with
a stricter matching threshold on the same common axis.

Each visit records its ID, calendar start/time grid, geometry/basis versions,
accessibility, tracking and travel-condition validity, first observed locations and
direction-specific traversals. Visit boundaries are real recording boundaries; compute
chunks and neuron dropout do not create visits. A changed graph needs the Phase 3
geometry adapter before comparing coefficient-space fields.

A minimal memory-mapped manifest is:

```json
{
  "fingerprint": "SHA256 of immutable source/configuration",
  "n_basis": 64,
  "n_covariates": 0,
  "design_grid": "complete-design-grid.npy",
  "metadata": {
    "neuron_ids": ["registered-cell-1", "registered-cell-2"],
    "basis_version": "arena-basis-v1",
    "geometry_version": "arena-v1",
    "visit_ids": ["day-1", "day-2"],
    "timestamps": ["2026-01-01T10:00:00Z", "2026-01-02T10:00:00Z"],
    "matching_threshold": 0.95,
    "quality_exclusions": "declared upstream"
  },
  "visits": [
    {
      "length": 180000,
      "counts": "day-1-counts.npy",
      "indices": "day-1-row-ids.npy",
      "availability": "day-1-available-neurons.npy",
      "tracking": "day-1-valid-tracking.npy"
    },
    {
      "length": 150000,
      "counts": "day-2-counts.npy",
      "indices": "day-2-row-ids.npy",
      "mask": "day-2-observed-entries.npy"
    }
  ]
}
```

Counts have `(T,N)` integer shape. A full boolean `(T,N)` mask is optional when
per-visit `(N,)` availability and `(T,)` tracking indicators suffice; these indicators
combine with a full mask if supplied. Design row IDs have `(T,)` integer shape and
refer to exactly identical complete rows `(G,B)`, including movement interactions.
Alternatively supply a per-visit `design` file `(T,B)` for continuous designs.
Optional `covariates` files have `(T,F)` and matching `n_covariates`.

`VisitSubset` reorders `visit_ids`, `session_ids`, `timestamps` and `visit_metadata`
alongside its sequence axis. Declare custom visit-axis arrays in `metadata.per_visit`;
common neuron/grid metadata is preserved. `source_visit_indices` records original
source indices even through nested subsets. Disk reads return owned bounded copies
from temporary mappings, so they do not retain file pages for the full recording.

Invalid position/direction masks all neural observations and supplies a finite
placeholder row. Do not concatenate valid rows across a gap. Known pauses retain
observed counts and the stationary spatial contrast. A placeholder stationary code
on a fully masked row carries no exposure; it is not observed stationarity. Real
transition covariates remain finite and causal through an interior gap; document
their missing-covariate policy separately.

The reader trims trailing fully unobserved bins and rejects empty visits. It checks
common axes and boolean masks, guards source-file edits in restart fingerprints,
and verifies deterministic likelihood replay. Files remain immutable throughout a fit.
Paths stay within the manifest directory. Known unvisited domain rows retain zero
measured exposure and the supplied spatial prior; predictions there are unsupported
MAP extrapolations, not observed zero rates or calibrated field intervals.

Save training-only support with row position/condition/geometry labels and requested
neuron indices. Record independent visits and actual traversals separately from
confidence-weighted occupancy. Later first visits cannot revise a saved training
summary. The Phase 2 data semantics support subsequent recurrence analyses; Phase 3
owns drift, gain, geometry and identity-error comparisons.
