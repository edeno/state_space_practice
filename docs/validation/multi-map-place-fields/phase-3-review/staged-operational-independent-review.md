# Independent staged execution review

Reviewer: Codex `/root/phase3_minimal_scope_review`, 2026-10-14.
[The source-bound receipt](staged-operational-independent-review.json) records the
reviewed runner, tests, manifests, configuration and ledger hashes.

**Disposition: bounded operational tooling approved; the pilot remains held.**
This local review ran no model fits or remote calls. Stage 0 is a validation-only
diagnosis and always reports `program_qualified=false`; the retained failed joint
audit and all scientific qualification requirements remain open.

Twenty-three focused checks passed independently: seven checks of the actual
launched Stage 0 snapshot in 5.25 seconds and sixteen queue checks in 1.50 seconds.
The [actual-snapshot review](actual-stage0-snapshot-independent-review.md) binds the
uploaded `b552ee47…ca608` version separately from the repository `3109013c…e82f1`
version and explains their two additional guards. Local process inspection required
approved access; sandboxed process checks failed closed before spawning workers.
The checks preserve optimizer/covariance results, exercise whole-record/stage caps,
prevent automatic retries, reject incomplete timing canaries and duplicate audit
grids, and terminate stubborn detached descendants after normal exits and timeouts.

The review rejected the initial watchdog implementation: a group leader could exit
on SIGTERM while a descendant ignored it and survived. The revision tracks owned
PID/start identities and applies TERM then KILL to surviving descendants. Stage 0
workers inherit their controller's process group, keeping RAM/GPU allocations
visible to the frozen monitor. Linux launch requires the exact frozen monitor
ancestor with whole-process limits of at most one hour, 64 GiB host RAM and 24 GiB
GPU allocation. The queue cleans captured descendants on every terminal path and
uses Linux orphan adoption for separate fit sessions. Local tests establish the
tested process behavior; they do not constitute Breeze hardware validation.
The final queue revision also reapplies CPU affinity to captured owned helper
threads and records cumulative checked/adjusted events, rather than unique TIDs.
Failed restrictions stop execution. Checks are periodic; brief intervals before
the next poll remain possible.

The queue also initially accepted process/resource success without a complete
recording result. It now rejects early core-fit returns, incomplete arm grids,
foreign configurations/roles/protocols, missing final diagnostics and changed
precision before accepting complete canary service times. The full numerical gate
requires the unique twelve draw/seed/fold combinations and declared largest K=3
fixture. Source and checkpoint identities bind Stage 0 workers and their controller.
Cold canaries require unique complete arm entries. Explicitly imported pilot
journals may retain abandoned attempts and must have a latest terminal entry for
every arm; resumed fragments cannot provide complete canary timing estimates.

Fit-free fixture construction extracted from the frozen numerical-audit source
produced exactly the Stage 0 training/query hashes, prior and spatial basis. The
objective, priors, likelihood and convergence/curvature tolerances are unchanged;
the 150/300/600 iteration ladder diagnoses training rather than qualifying a new
scientific budget.

All 24 pilot job dictionaries equal their original frozen declarations. The two
canary configuration checksums match, and 184 parent records remain deferred.
The canary dry run against the archive extracted with metadata retained verified
all 492 inventory files and the declared frozen source SHA; it started no children.
One/four/24-hour figures are spending ceilings, not ETAs. Pilot admission still
requires pinned full numerical qualification and complete canary timings; a
50% buffered service-time projection must fit the allowance. Expected unsupported
null abstention is retained as a result. Unequal positive/null fixture sizes limit
the pilot to case-specific results and matched contrasts within recordings.

This review does not approve automatic pilot dispatch, establish scientific
recurrence, or complete Phase 3. The remote run must preserve the native source
freeze and configured resource wrapper; timing and final evidence need subsequent
review after they exist.
