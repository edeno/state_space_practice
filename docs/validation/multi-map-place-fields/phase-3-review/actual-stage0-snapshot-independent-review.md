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
