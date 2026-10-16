# Phase 3 execution: questions, method and status

[← back to PLAN.md](PLAN.md)

## Questions, in order

1. **Does an earlier population map return?** Learn early templates, then test
   whether later visits re-express one after an observed intervening different
   pattern, on common position/direction support.
2. **Can we distinguish switching from continuous change, and recognize when both
   occur?** Compare static maps, continuous spatial/directional drift and maps
   with within-map drift on identical observations.
3. **Is a shared population map needed, or can local changes explain the
   activity?** Compare independent or grouped field changes, gain and shared
   noise with the shared-state explanation, including held-out neurons.
4. **How much apparent change reflects changing map usage versus changing
   fields?** Separate occupancy changes from within-map changes at fixed
   position/direction, with uncertainty.

Prediction at positions the animal has not yet visited is a separate question,
since it needs field uncertainty that supported-position comparisons do not.
It was taken up after Questions 2 and 1.

## Method

Each question uses one comparison notebook:

1. Simulate recordings from known mechanisms.
2. Fit candidate families on training visits.
3. Score query visits by held-out cross-panel prediction, on targets supported
   in training (`simulate/mechanism_measurements.py`). Use
   `FieldDriftReference.predict_frozen_fields`: fields are frozen at the
   training mode, the map path is marginalized exactly, and future drift is
   integrated by Laplace.

Seeds are the replication unit. Evaluation seeds and calibration seeds are
disjoint, and detection margins come only from the calibration seeds' null
scenarios.

Each recording's JSON records its config, seed and commit. Summaries and a short
README are committed; per-recording files are regenerated from the README's
commands.

## Status

| Question | Status | Evidence |
| --- | --- | --- |
| 2: switching versus drift | Answered on simulations | [Seed-replicated results](../../validation/multi-map-place-fields/switching-vs-drift/README.md): switching detected in every switching recording and drift in 90–100%, against single-map, drifting and shared-rate alternatives; shared-rate changes are called switching in 5–10% of recordings |
| 1: returns | Answered on simulations | [Seed-replicated results](../../validation/multi-map-place-fields/map-returns/README.md): at 50 neurons every return is called and no continuation, new map or null is; at 4 neurons 15% of new maps are also called returns |
| 3: shared versus local | Partly addressed | The [switching-versus-drift](../../validation/multi-map-place-fields/switching-vs-drift/README.md) and [map-return](../../validation/multi-map-place-fields/map-returns/README.md) comparisons include cell-by-cell field changes and shared rate changes. At 50 neurons cell-by-cell changes are never called switching, rate changes are in 10%, and almost none is called a return; at 4 neurons cell-by-cell changes are called switching in 45–60%. Held-out neurons and a direct shared-versus-local contrast remain |
| 4: usage versus fields | Not started | |
| Unvisited positions | Partly answered on simulations | [Seed-replicated results](../../validation/multi-map-place-fields/unvisited-positions/README.md): 90% intervals cover 0.89–0.90 of passes within 10 cm of training but 0.82–0.86 beyond 25 cm with the learned prior, with upper-tail misses from the light-tailed Gaussian field prior; the map is identified everywhere at 50 neurons |

## Earlier bounded campaign

Before this method, Phase 3 ran bounded studies under staged queues, freezes,
resource budgets and per-stage receipts. Question 1 was delivered with retained
specificity limits. Question 2's integrated importance-sampling comparison left
every confirmation case unresolved, because K=2 predictive integrals failed their
effective-sample-size gate. Those notebooks, scripts, tests, artifacts and this
file's full execution ledger are preserved at commit `e6706a4`.
