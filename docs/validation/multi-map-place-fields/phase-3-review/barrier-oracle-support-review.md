# Fit-free barrier support review

Reviewer: Codex `/root/barrier_support_audit`, 2026-10-14. This review generated
small fixtures locally, used one BLAS thread, and performed no model fits, remote
calls or benchmark dispatch. It changes no frozen source, plan or ledger.

[The reproducer](barrier_oracle_support_review.py) applies the actual
`SharedMapSupport` implementation with **generator states substituted for fitted
map probabilities**. [The receipt](barrier_oracle_support_review.json) preserves
22 frozen positive-control records and eight validation-only duration checks.
These are true-state context exposures, not fitted recovery, fitted support,
predictive scores or power. An incorrect learned state partition can produce
different support; these percentages are not mathematical bounds for arbitrary
fitted partitions.

The inspected current and unpacked frozen sources have identical SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `simulate/barrier_cycle.py` | `deddc4561f474bd153b04de91fb97dd50569d7b34167dfb9447163ed1ba1beab` |
| `multi_map_diagnostics.py` | `12d775c1f44a70463a2994a9a2f243a44255beedf86da320ffc078ab1218e8e7` |
| `notebooks/multi_map_phase3_extended.py` | `6044a845a10bbc2a45ea03869e079d96bdca3c1b006788aaa489bfaa723acb57` |

The frozen reference manifest SHA-256 is
`5d35b6959436a45e2835f7c941f5bc24e97dc585d7790aa73a28e4360e58fde5`.

## Coverage finding

Training uses visits 0–5, validation 6–7, and final prediction 8–11. Support needs
at least one observed second and two independent training visits **in each map**
at the same physical bin, travel/stationary condition, geometry, measured route,
phase, speed and registered cell. The final support gate is 80%; the runner does
not separately apply an 80% validation-domain gate.

Early insertion leaves only two open-geometry training visits (0,1); late insertion
leaves only two blocked-geometry visits (4,5). In these epochs a context must occur
in both maps within both visits. Short 40-bin trials leave several intended
positive controls poorly supported even with the true state sequence.

Return and map-specific-drift controls have identical context/state exposures:

| Schedule | Final-role seed | Validation support | Final support |
| --- | ---: | ---: | ---: |
| Early | 2200 | 77.57% | 96.54% |
| Early | 2201 | 88.99% | 91.67% |
| Late | 2200 | 78.93% | **75.79%** |
| Late | 2201 | 75.79% | 84.12% |
| Sham | 2200 | 99.37% | 99.06% |
| Sham | 2201 | 99.37% | 98.90% |
| Reverse route | 2200 | 80.29% | 95.39% |
| Reverse route | 2201 | 89.10% | 92.61% |

The held-out rank10 late schedule uses 60-bin trials. Final support for held-out
role seeds 2300–2305 is **73.81%, 75.52%**, 88.74%, 88.25%, 91.84%, and 91.95%,
respectively. Validation support is 63.11%, 67.09%, 84.52%, 86.33%, 85.77%, and
86.26%. The bold final fractions cannot satisfy the coverage gate under correct
recovery of the intended maps. Retain these frozen failures as support stresses.

## Separate adequate-support positive

Using only validation-role seeds 2100/2101, increasing trials from 40 to **120
bins** gives 94.36–95.93% validation support and 96.47–96.97% final-visit support
across early and late schedules. A visit lasts 288 seconds instead of 96 seconds.
The same check at 240 bins gives 96.09–96.78% validation and 97.11–98.05% final
support, with twice the duration again. These validation checks assess coverage
only; they do not establish fit convergence or positive predictive effects.

A separately frozen 120-bin configuration would provide a better covered
positive control without changing or removing the original controls. This review
does not authorize or launch that additional execution.

Reproduce from the repository root:

```sh
JAX_ENABLE_X64=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python docs/validation/multi-map-place-fields/phase-3-review/barrier_oracle_support_review.py \
  --frozen-source-root /private/tmp/ssp-phase3-reference-frozen1/unpacked \
  --out /private/tmp/barrier-oracle-support-review.json
```

The frozen-source argument is optional on another machine. When supplied, the
script rejects differing source hashes before generating fixtures. The original
receipt was produced in 5.4 seconds locally; elapsed time is not a model benchmark.
