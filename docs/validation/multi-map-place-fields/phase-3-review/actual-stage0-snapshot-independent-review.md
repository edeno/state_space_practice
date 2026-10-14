# Review of the actual launched Stage 0 snapshot

Reviewer: Codex `/root/phase3_minimal_scope_review`, 2026-10-14.
[The source-bound receipt](actual-stage0-snapshot-independent-review.json) records
the exact uploaded snapshot, archive, launch receipt, differences and tests.

**The actual diagnostic snapshot is approved.** Its SHA is
`b552ee477ab2c3ec3c0d48c36aee0aa6c3d5bdd02304826a1923b5407dbca608`,
inside the approved archive SHA
`2f28631874b1d41140ca4245e8cc8ad7ac324d43cce77a59369406c4a2badaef`.
It differs from the repository script SHA `3109013c…e82f1`; the running source
must not be described as that latest version.

Only two guards were added after the tooling freeze. The repository CPU parser
rejects oversized ranges before expanding them; the launched run requests exactly
eight CPUs, 88–95, and retains the final eight-CPU validation. The repository
controller also stops explicitly after a failed joint optimizer returns missing or
nonfinite diagnostics. The parent reports a finite 300-iteration training pass, so
that failed-training guard does not affect the current prediction. The launched
ladder remains capped at 150/300/600 iterations, twenty minutes per probe and one
hour overall.

Fixture construction, numerical methods/tolerances, worker/controller/checkpoint
identity checks, descendant cleanup, inherited monitored process group and verified
RAM/GPU/wall limits are identical. Seven lightweight tests ran directly against an
import of the immutable launched snapshot and passed in 5.25 seconds. The review
ran no model fits or remote calls and did not modify uploaded source.

CUDA helper-thread affinity enforcement is a separately recorded operational
intervention. It does not change the frozen diagnostic source or establish a
scientific result. Both script versions keep `program_qualified=false`; the full
audit and later pilot admission gates remain required.

## Native diagnostic artifacts

The completed native artifacts preserve the approved `b552ee47…ca608` tooling.
The controller and all three workers record identical source dictionaries, and
all 369 numerical-source entries match the frozen archive. Training checkpoint
and saved-result checksums match the raw collection and its summary. This artifact
review ran no fits or remote calls.

The native 150/300/predict workers have identical input hashes:
`ba9345bb…3c683f` for training and `02ba7fd8…6bc3a8` for the query. These differ
from the earlier local hashes `848d90bd…89bdd` and `31e05aa0…9bb5`. The prior
fixture-equivalence check applies to the local platform only. The cause of this
byte-hash difference is unestablished; do not claim byte-identical local/native
inputs or byte identity with the original retained native failure, which recorded
no corresponding input hashes. The native ladder compares the same inputs/source
within this diagnostic.

The 150-iteration training attempt failed the existing convergence check. The
300-iteration allowance passed after 161 accepted iterations. Prediction failed
the second proposal's existing convergence check at 300 iterations; its recorded
Hessian condition is 24,968,857 and maximum Newton step is 28.65. This is a failed
single predictive diagnostic, with no qualified integrated prediction or completed
draw/seed/fold audit. No numerical tolerances were changed.

Whole diagnostic process time is 296.524 seconds, with 1.557 GiB group RSS and
3.469 GiB sampled GPU allocation peaks. These instrumented, compile-inclusive
measurements do not provide complete-recording timings or a pilot ETA. Both the
controller and summary report `program_qualified=false`; timing canaries and pilot
remain held.

The corrected terminal receipt records zero active fits/monitors and eight stopped
dispatchers. Its linked original receipt had classified four stopped dispatchers
as fits; both receipts are preserved. Review verifies the supplied checksums and
classification correction, without independently querying remote processes.
