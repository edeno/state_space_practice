# Independent corrected-v2 dimensional stability review

Reviewer: Codex independent reviewer `/root/phase2_independent_review`.
Review ID: `phase3-native-stability-review-20261014`.
Frozen numerical commit: `f32b71acfeaa439469d1af400166f03e3f75e2db`.
Archive SHA: `7cfdb3b33a41aa4c0b7f59746cbc8548cf3cef630c2a6c3b2a19ff3bdc9b2d58`.

**Disposition: both predeclared fixed-selected-model numerical stability checks
pass. The corrected field-only K=2 and within-visit OU gain references are stable
for these two recording inputs at their actual latent dimensions. This is not
general mode-coverage, calibration, mechanism, or final-ensemble approval.**
At the time of this audit, the 126 CPU and two GPU jobs and final archive/report
still required completion review. The subsequent
[final artifact review](final-report-review.md) records their completion and the
bounded delivery's review approval, with broader scientific gates still open.

The [proper-prior remediation review](proper-prior-remediation-review.md) records
the mathematical correction and independent local tests before this corrected
freeze. The earlier `9905b49` development/v1 proposal and failed tail qualification
remain historical evidence; their scores and uncertainty gates are not relabeled
as corrected-v2 results.

## Native checks and evidence binding

The reviewer authored [selected_model_stability.py](selected_model_stability.py).
The implementer executed it on breeze in the corrected frozen software environment,
where regenerated measured inputs match the original byte fingerprints. The
reviewer independently read both audit outputs and their original record inputs,
recomputed their SHA and score ranges, and compared all four audit source hashes
to Git `f32b71a`.

For each audit, the original record SHA, measured-input fingerprint, complete
protocol, and frozen prediction match the audit's stored metadata. The already
selected point initializer replays with zero score difference. No candidate
selection was repeated. Every fitted parameter/hyperparameter is held fixed while
draw budgets `256/1024` cross offsets `0/10000/20000`. Neither audit reports a
source change. All twelve estimates and all 24 complementary neuron folds remain
available in [native-stability-evidence.json](native-stability-evidence.json), which
also stores the original audit artifact hashes and fixed-model hashes.

| Audit input and selected reference | Latent dimension | Target entries | Score range width, nats/entry | Minimum fold ESS | All six estimates resolved |
| --- | ---: | ---: | ---: | ---: | --- |
| Shared-noise 1400, within-gain tau=3s/sigma=0.3 | 255 training + 60 future = 315 | 6557 | 0.0000659889 | 31.134 | Yes |
| Clean Markov 1400, K=2 uncertain static fields | 272 field coordinates | 14592 | 0.0000278076 | 33.738 | Yes |

Both range widths are below the predeclared **0.002 nats/target entry** practical
criterion, and every estimate lies within that margin of its original frozen
prediction. At offset zero and 256 draws, both predictions reproduce exactly.
The K=2 audit retains integrated A-only state computation and reports zero ambiguous
label mass in every fold. Shared gain uses `q=0.06`, mean reversion `1/3` per second,
and one population drift amplitude; the static K=2 reference has `q=0`.

These are numerical repetitions of **two already selected recording models**, not
twelve new recording replicates. The clean-Markov audit used an early duplicate
of recording 1400 under the same frozen settings/software; the original audit input
is archived by its recorded SHA. If the main batch later writes a recording with
different elapsed-time metadata, its audit lineage remains the archived early
input, with numerical/config/input equivalence checked separately. It must never
increase the six-record cohort denominator.

The native checks address actual K=2 field/state integration and a 315-dimensional
field/OU trajectory, extending the scalar and factorized controls. They do not
prove unseen-mode coverage or stability for every final case. Sparse factorized
272-dimensional controls remain unresolved even at 4096 draws in the independent
proper-prior probe. Those failures remain retained.

## Reporting review and fault checks

The reviewer did not edit `notebooks/multi_map_phase3_report.py`. During review,
the implementer corrected these reporting-only issues:

- Rejected or incomplete records had retained gains included in gain means and
  plots. The report now retains `raw_gain` while excluding an ineligible gain.
- Wrong seed/scenario/role/protocol and repeated measured inputs could be counted
  as independent valid records. They now remain invalid/unresolved within the
  planned denominator.
- An unknown source-stability flag (`None`) passed a truthiness check. Successful
  stability now requires the Boolean `False` explicitly.
- Auxiliary calibration/J16 artifacts bypassed corrected-freeze provenance and
  cohort identity checks. Their exact artifact SHA and declared seed/role sets
  now bind them to the freeze receipt.
- Internally consistent primary file hashes could disagree with the actual frozen
  receipt while keeping its commit label. Primary numerical hashes now match the
  normalized frozen file set and commit. The
  [retained pre-fix output](reporting-probe-before-source-binding.json) shows that
  setting the field-uncertainty SHA to zeros in both available records originally
  left both `complete`; the corrected report marks both `invalid`.
- Comparator CSV rows now expose record status and provenance errors alongside
  their raw model/score status, so an invalid source cannot look like a qualified
  model comparison in the standalone CSV.

The standalone [fault probe](reporting_checks.py) uses copied JSON fixtures outside
the real result directory and never fits a model. The initial **19 checks passed**;
the final follow-up extends this to **33 passing checks** in
[reporting-probe.json](reporting-probe.json). Its recorded source SHA identifies
the tested reporting snapshot. It tests changed/unknown source, wrong IDs/protocol/
registration/clean settings, missing provenance, partial gains, duplicate inputs,
the exact zero-of-six interval, baseline missing-record denominators, auxiliary
receipts and seed/proposal identities, unverified J16, and primary source/receipt
mismatch. Ineligible primary records remain in the 126 planned CPU slots; stale
or incorrectly identified auxiliary artifacts stop report assembly.

The available-record preview retains **108 primary + 6 validation + 12 sensitivity
slots**, with two complete and 124 missing at the time of the fault probe. This is
an intentionally partial preview, not a completed ensemble. Missing/unresolved
records do not become successful negative mechanism decisions. The 95% exact
positive-procedure-rate interval for zero of six still has upper bound **0.45926**;
six recordings cannot tightly bound rare false calls. Gain bootstrap intervals use
only eligible available recording gains and expose their denominator.

## Scope preserved

The 80% both-map support gate does not restrict the entire frozen score or physical
separation calculation to the common map domain: scores retain pooled support,
and up to 20% of entries can lack both-map support. Procedure flags therefore
remain a bounded pilot diagnostic rather than a generally identified biological
map contrast. Integrated uncertainty supports K<=2; a larger static point K is
descriptive. Default joint shape/contrast drift is coupled across map templates;
independent per-map drift, learned local groupings, chronic registered-cell data,
and physical new-space calibration remain open.

Corrected field calibration has six records/mechanism, all ESS-qualified: matched
supported mean coverage **0.95833**, new-location **0.91667**; physical mismatch
supported **1.0**, new-location **0**. These replace the historical v1 numbers only
in corrected-v2 summaries. They are small latent-field interval controls, not
future-count or biological calibration. Oracle-state credible-set coverage must
remain accompanied by mean set size and its true-fields/true-transitions limitation.
J16 remains a single-session smoke with unclassified units and unresolved integrated
K=2/joint comparisons; no cross-day or mechanism conclusion follows.

Final artifact validation, queue/resource receipts and each completed recording
cohort are now assessed in the [final review](final-report-review.md). This native
stability disposition remains limited to its two selected models. No numerical
source or frozen setting was changed by the reviewer.

## Reproduction

```sh
UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl \
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python \
docs/validation/multi-map-place-fields/phase-3-review/reporting_checks.py \
--input /private/tmp/ssp-phase3-freeze-v2/results \
--output /private/tmp/ssp-phase3-report-fault-repeat \
--summary /private/tmp/ssp-phase3-report-fault-repeat.json
```

The audit and fault scripts pass Ruff check/format. Native audit execution and
the final full batch remain distinct evidence from the reviewer's local independent
math, test, and reporting checks.
