# Phase 2 reader, output and restart contracts

The dense API remains the numerical reference. A replayable recording supplies
independent visit lengths and a common neuron/basis axis, plus deterministic reads
of design and transition-covariate rows and count/mask blocks. Reads accept explicit
visit, time and neuron slices. A compute chunk never introduces a visit boundary.
No full recording or full padded design is required by the streaming API.

Recordings identify their immutable source, common neuron IDs, basis/geometry
version, visit IDs and calendar times. Registration confidence, accessible domain,
first visits and movement validity belong in the input metadata. Readers mask absent
or uncertain neuron matches and invalid tracking/direction, retain interior gaps,
and supply finite placeholder design rows. Known stationary position coding remains
observed. A stricter matching threshold is a separate sensitivity recording.

Exact forward inference carries normalized log messages within each visit. The
backward pass replays bounded emission blocks using saved forward boundaries; an
edge belongs to its source block, including the cross-chunk edge; the next emission
and transition arrive through the backward boundary carry. E-step
responsibilities are immutable during every M-step, including all Newton and line
search passes. Spatial and transition priors enter once in the pooled objective.

Streaming results are explicit objects with a scalar likelihood and pooled
statistics. Retention modes are summaries or disk; disk arrays are read by visit
and slice. Ordinary dense fitted posterior attributes remain unset after a streamed
fit. Paths use disk backpointers. A fit checkpoint publishes parameters, configuration,
source identity and completed iteration atomically; restart continues from the last
accepted iteration and rebuilds transient E-step files. Interruption inside an
iteration replays that iteration, without repeating its update or prior.

Memory accounting includes persistent weights/basis, bounded time/neuron blocks,
bounded solver curvature, forward-boundary checkpoints, optional disk outputs and
initialization. Disk storage and OS cache are reported separately from device working
memory. Large-recording SGD is unsupported until checkpointed derivatives have their
own numerical and resource evidence; resetting arbitrary time chunks is invalid.
