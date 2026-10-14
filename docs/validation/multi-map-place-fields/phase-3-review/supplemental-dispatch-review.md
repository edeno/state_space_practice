# Independent supplemental dispatch and precision review

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Date: 2026-10-14. Scope: reporting and read-only dispatch provenance. No numerical
implementation, model, data, budget, seed or selection was changed by this review.

**Disposition: the corrected supplemental binding and explicit auxiliary guards
pass the independent review.** This permits the operational split of the already
frozen execution. It does not establish finished execution or scientific success;
the retained seed2101 numerical failure and final artifact review remain open.

## Frozen jobs and actual process environment

The [read-only native snapshot](supplemental-dispatch-native-snapshot.json) of
`/home/edeno/ssp-phase3-full-20261014/reference-frozen1` verifies:

| Cohort | Original jobs | Started original prefix | Supplemental jobs | Set overlap / missing / foreign |
| --- | ---: | ---: | ---: | --- |
| Reference | 208 | 9 | 199 | none / none / none |
| Qualification | 20 | 3 | 17 | none / none / none |

Every supplemental job dictionary equals the original declaration. Supplemental
names are unique. The reference remainder manifest SHA is
`56139326c60621446dc4c6a08aa651ccaf2073fb59e29e56f4fdcafa3bba95d9`;
the qualification remainder SHA is
`946ba060e188a8ce13375778ce6a7276355773f8f147d4a6311642ce75cea565`.
They bind original manifest hashes `5d35b6959436a45e2835f7c941f5bc24e97dc585d7790aa73a28e4360e58fde5`
and `e0623baf6bee6311b4c34f677591a251ffe80200fd20be330370e2caa1485580`.
Both new dispatches and original receipts use numerical source inventory SHA
`5e71f6d3f7d1ae13536aaac0689e3e996231a091b37cc226cfa8ac53ac182e9a`.
All recorded source-file hashes match the actual native files; none changed.

Selected reference children have `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `JAX_ENABLE_X64=true`. Actual fit processes still show
roughly **464–501 OS threads** from other pools. The intervention limits BLAS/OMP
oversubscription; it does not make each fit a single-threaded process. Concurrent
host workloads and the two dispatch environments belong in the operational
resource receipt. Existing original fits continue under their existing environment.

## Retained routing failures and corrected behavior

[supplemental_dispatch_faults.py](supplemental_dispatch_faults.py),
[results](supplemental_dispatch_faults.json) and
[source snapshots](retained-dispatch-report-sources.json) retain the first
reporting failures:

1. **P1 — Undeclared supplemental folder accepted.** The reference report at
   retained source `eef9e1a658ac978418bf7096269207d582c3dbffd3ae9abb008522dac9141d23`
   selected any existing supplemental receipt for an original job, including
   a job not listed in the supplemental manifest. A fully bound, arbitrary
   positive reporting fixture still qualified. Routing must require membership
   in the exact validated supplemental job set.
2. **P2 — Duplicate supplemental names accepted.** The same reference source
   accepted repeated supplemental names. Auxiliary source
   `319152d0d769214832715034e0dedbeff30e16a8d162ac5d75bbf96fd61a85ce`
   accepted repeated names when both rows remained `not_started`. Uniqueness must
   be checked independently of receipt status.

The parent fixed these in reporting only. The source-bound
[dispatch_precision_remediation_review.py](dispatch_precision_remediation_review.py)
and [results](dispatch_precision_remediation_review.json) pass **25 controls**:

- Valid split-root reference and auxiliary aggregation retains the original
  denominator. Auxiliary evidence paths resolve to the actual original and
  supplemental files with matching checksums.
- Undeclared supplemental folders, repeated supplemental names, original/extra
  duplicate receipts and changed source reject. The reference manifest's protocol
  must also match the supplemental declaration.
- Prediction/resolution payloads require explicit x64. Information controls require
  their recorded seed and draw budget. Numerical audits require the frozen
  K=3/N=6/rank8/9,600-bin/map-specific Q=.02 elapsed-clock shape and twelve planned
  predictions. Incorrect/missing precision, foreign seeds/draws and altered audit
  dimensions reject.

Tested report sources are
`f5aeddc9700161ecc25ffdc1a14374271acf68262bff0480301fbd99ba2c49b5`
(reference) and
`266d49a7584dd3df26a8aeebaa2e9988c91ec897da5082611caaeb33bd88aac8`
(auxiliary). Neither changed during the probe. Both new probe scripts pass Ruff
formatting/checks. Fixture scores/coverage values are arbitrary and never serve
as final scientific evidence.

## Original-prefix recovery condition

Original dispatchers are paused while their monitored children continue. A
terminal monitor receipt can support a separately identified recovered outer job
receipt once the child is finished; preserve the original journal/resource files,
source/manifest/job identity and result checksum. Process success still does not
imply numerical success, as the retained seed2101 failure demonstrates.

If an original monitor ends with `per_fit_wall_limit_exceeded`, that recording is
still partial: the frozen journal needs its remaining arms resumed. Do not treat
the capped arm as a completed recording or retire its continuation merely because
the monitored process exited. Retiring the paused dispatcher must not dispatch
the remainder a second time or lose these partial continuations. Final artifact
review must account for the full original 208/20 denominator across both roots,
all resource segments and any separately bound recovery/continuation receipts.

The earlier [numerical/state/resume review](cached-objective-state-resume-prefreeze-review.md)
and [whole-plan gap audit](full-plan-gap-audit.md) retain their scope. Dispatch
provenance approval does not close scientific qualification, missing analyses,
physical 24-GB-device or unavailable chronic biological-data gates.
