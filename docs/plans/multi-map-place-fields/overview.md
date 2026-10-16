# Overview — Scope, dependencies, integration, risks

[← back to PLAN.md](PLAN.md)

**Current status, 2026-10-14:** Phase 1's static single-session model and Phase 1a's
stable bidirectional fields are implemented and independently reviewed on
`feature/multi-map-place-fields-reference` (`25f1bd5`, `876b47c`). See the
[phase-status table](PLAN.md), [supported API](../../multi-map-place-fields.md),
and [acceptance evidence](../../validation/multi-map-place-fields/phase-1-review/README.md).
The [directional report](../../validation/multi-map-place-fields/directional-fields/README.md)
adds direction validity, training-only support, saved predictions and a frozen two-regime
comparison, retaining incomplete-coverage failures. The
[stationary follow-up](../../validation/multi-map-place-fields/stationary-real-data/README.md)
adds observed stationary spatial tuning and a contiguous J16 route comparison,
preserving pauses and retaining the lack of a selected-model test improvement.
Phase 1b event/history transitions are implemented on
`feature/multi-map-event-transitions` and independently reviewed (`cb91278`, `20353d2`). The user
approved extracting the shared prerequisite separately; other switching-family
integrations remain open. Phase 2's masked visits, streamed fitting and restart
implementation has merged into the original branch at `74b55af` after remediation
and independent approval; physical 24 GB and full chronic resource gates remain open.
Phase 3's bounded local-heading, visit/local/drift/gain and uncertain-field references
are committed at `ba6396b`, with corrected frozen workflows at `f32b71a`.
The user authorized synthetic evaluation and J16 smoke without a chronic
biological recording. Questions 2 and 1 are now answered on simulations
([switching versus drift](../../validation/multi-map-place-fields/switching-vs-drift/README.md),
[map returns](../../validation/multi-map-place-fields/map-returns/README.md)) with seed-replicated held-out prediction. The earlier bounded report, preserved at `e6706a4`,
delivered 126 CPU records, two A100 allocation-budget comparisons and calibration;
the primary study is largely unresolved (one positive procedure flag in 108,
versus two in six clean controls). J16 supplies no mechanism conclusion.
Phase 4 is not started. Static-field state inference is exact
conditional on fitted parameters. Independent quadrature, proper-prior tail controls
and native selected-model seed/budget audits qualify the bounded integrated reference;
finite-dimensional mode coverage is still a limitation. Physical new-space
calibration and biological/chronic mechanism discrimination remain open.

A population-level switching model of spatial maps. At each time bin a shared discrete
state `s_t ∈ {1..K}` selects which of `K` maps generates spikes at the animal's *actual*
position: `y_{n,t} ~ Poisson(exp(Z(p_t) · w_{n, s_t}) dt)`. Scientific targets: spontaneous,
reversible, speed-correlated map switching in medial entorhinal cortex (Low et al. 2021,
*Neuron* — k-means on population vectors identified the map states, and remapping
covaried with running speed) and coexisting CA1 maps of one environment (Sheintuch et al.
2020, *Current Biology*); the theoretical framing of remapping as inference over a hidden
context state is Sanders, Wilson & Gershman 2020, *eLife*. The HMM machinery is textbook
(Rabiner 1989: forward–backward and Viterbi); the model-selection criterion is Schwarz 1978
(BIC); the smoothness penalty is the P-spline difference penalty of Eilers & Marx 1996.

This is distinct from the deferred represented-state plan
(`docs/plans/2026-04-05-ca1-represented-state-switching.md`): there the represented
*position* switches away from the tracked position; here the *map* switches while the
position is the animal's.

## Scientific target and literature

**Operating target, 2026-10-12:** complex environments and chronic recordings with
thousands of simultaneous units, using 24 GB GPUs and A100s. Treat branches, loops,
rooms, barriers and sparse revisitation as central inference cases. The
[geometry and scale design](complex-environments-and-scale.md) specifies resolution
checks, local direction features, disk-backed data, exact chunked HMM processing,
batched GLM updates and measured population/chronic workloads. Geometry correctness,
calibration and feasible end-to-end fitting must be demonstrated together; a graph
basis interface alone is insufficient. These are targets, not current capabilities.

**Updated 2026-10-12:** distinguish continuous representational change from switches
between reusable population maps. Long recordings let us test A–B–A recurrence, pool
observations across repeated map visits, and separate changes in map usage from changes
within maps. These are hypotheses to compare, not properties guaranteed by an HMM fit.
Learning and environmental interventions are explicit targets. The
[sampling and barrier design](sampling-and-barriers.md) separates observed silence,
unvisited fields, inaccessible space and missing cells, and specifies how to learn
from first visits without manufacturing apparent remapping.
Observed travel direction belongs in the field model, and directional selectivity
may itself evolve with experience. Model that alternative before interpreting extra
states as a growing map repertoire. Fixed-K predictive comparisons come first;
posterior count uncertainty and sequential discovery are a later capped-library
prototype, with first supported expression kept distinct from biological birth.
A [small joint drift/switching prototype](drift-and-discrete-states.md) is required
before interpreting those counts biologically: stickiness alone can partition
continuous change into long-lived states.
The [novelty audit](novelty-and-evidence.md) records additional close methods and
field-level evolution studies. Our candidate contribution is a scalable, geometry-aware chronic
comparison against both drift and local field/assembly changes; novelty remains
unestablished until the capability audit and smallest decisive benchmark pass.

| Evidence | Design implication |
| --- | --- |
| [Sheintuch et al. 2020, Current Biology](https://doi.org/10.1016/j.cub.2020.02.018): multiple CA1 maps in the same familiar environment recurred over weeks; switches occurred between separate visits. | Share maps across visits and days, respect visit boundaries, and include a fixed-map-per-visit reference. Do not cite this as evidence of rapid within-visit CA1 switching. |
| [Low et al. 2021, Neuron](https://doi.org/10.1016/j.neuron.2021.07.005): reversible, population-coordinated MEC remapping during an unchanged task, correlated with running speed. | Shared latent map state and optional transition covariates; transferring MEC switching dynamics to CA1 requires validation. |
| [Sanders, Wilson & Gershman 2020, eLife](https://doi.org/10.7554/eLife.51140): a theory of remapping as hidden-context inference. | Conceptual motivation, not a claim that our finite HMM recovers the animal's beliefs or proves an attractor mechanism. |
| [Ziv et al. 2013, Nature Neuroscience](https://doi.org/10.1038/nn.3329): changing ensemble membership with stable fields among recurring cells over weeks. | Track neuron identity and availability; retain stable-map and drift alternatives. |
| [Climer et al. 2025, Nature](https://doi.org/10.1038/s41586-025-09245-y): drift persists with highly reproducible sensory environments and behavior. | Test a continuous-drift baseline; a finite-state fit can discretise continuous changes into spurious maps. |
| [Dupret et al. 2010, Nature Neuroscience](https://doi.org/10.1038/nn.2599): CA1 reorganisation around learned goals and stabilization/reactivation related to memory performance. | Estimate learning independently from behavior and test whether neural state predicts later performance beyond behavioral history. |
| [Alvernhe et al. 2011, European Journal of Neuroscience](https://doi.org/10.1111/j.1460-9568.2011.07653.x): a barrier elicited local changes near the blocked route, while distant fields were unaffected. | Include local geometry-aware alternatives, distinguish insertion from encounter, and do not require global remapping. |
| [Geva et al. 2023, Neuron](https://doi.org/10.1016/j.neuron.2023.05.005): time and experience affected different aspects of representational drift. | Include elapsed time, cumulative experience and sampling history separately in learning/manipulation analyses. |
| [Navratilova et al. 2012, Frontiers in Neural Circuits](https://pmc.ncbi.nlm.nih.gov/articles/PMC3282921/): directional selectivity developed through experience-dependent firing-rate remapping. | Include position-dependent directional emissions and an evolving-directionality single-map comparison before interpreting additional maps. |
| [Mehta et al. 2000, Neuron](https://pubmed.ncbi.nlm.nih.gov/10774737/): experience-dependent asymmetric field shapes. | Distinguish directional rate contrasts from spatial shape changes; both can vary within a map. |
| [Fox et al. 2011, Annals of Applied Statistics](https://ics.uci.edu/~sudderth/papers/aoas11hdphmm.pdf): a sticky HDP-HMM for an unknown number of persistent states. | Motivate a capped Bayesian library with count uncertainty and persistence; this prior does not establish biological map birth/death times. |
| [Linderman et al. 2016, Journal of Neuroscience Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC4801699/): HDP-HMM inference from rat hippocampal spikes. | Direct neural precedent; its latent states represent spatial location/topology, whereas ours index whole maps conditional on observed position. |
| [Linderman et al. 2017, AISTATS](https://proceedings.mlr.press/v54/linderman17a.html): recurrent switching linear dynamical systems. | A discrete/continuous modeling lineage for the joint prototype; not a ready-made unknown-count drifting-field model. |
| [Costacurta et al. 2022, NeurIPS](https://papers.neurips.cc/paper_files/paper/2022/hash/96b3aa81a9e593ca5e9b184756034a43-Abstract-Conference.html): continuous behavioral variation can generate duplicate ARHMM states. | Test whether inferred extra maps survive allowing continuous variation within maps; evidence by methodological analogy, not direct place-field evidence. |

Phase 1 is a useful single-session model. Chronic-recording claims require
[phase 1a](phase-1a-directional-fields.md), [phase 2](phase-2-long-recording-support.md)
and the controls and predictive tests in
[phase 3](phase-3-recurrence-versus-drift.md). The observation model is for binned spike
counts; fluorescence from imaging papers is not automatically a compatible Poisson
observation. Any imaging benchmark needs a justified observation/preprocessing model.

## Current codebase integration points

The delivered module is `src/state_space_practice/multi_map_place_field.py`, with
HMM helpers in `utils.py`, the compatible simple simulator in `simulate_data.py`,
and reusable complex-graph simulation/evaluation under `simulate/`. Registrations
and user documentation are delivered; whole-package mypy covers the new module.
Existing public model behavior is preserved. The integration notes below record
the original design; line references predate the implementation, so inspect the
current source and API guide before extending it.

- `src/state_space_practice/utils.py:1769-1824` — `hmm_viterbi`: reused unchanged for the
  Viterbi path (phase 1). New `HMMPosterior`, `hmm_filter`, `hmm_forward_backward` are
  inserted after it ([designs A](designs.md#a-exact-hmm-forwardbackward-in-log-space)).
  Phase 1b consumes the recurrent plan's `(T, K, K)` branch of `hmm_viterbi` through an edge-stack adapter; the 2-D path stays
  bit-identical (existing test `tests/test_utils.py:703-712`).
- `src/state_space_practice/utils.py:1722-1759` (`make_discrete_transition_matrix`),
  `:1827-1847` (`zero_preserving_log`), `:1895-1921` (`find_permutation`), `:1857-1892`
  (`compute_state_overlap`), `:1016-1041` (`validate_count_array`), `:1044`
  (`validate_finite_array`), `:1113-1158` (`validate_int`), `:1161-1184`
  (`validate_scalar`), `:1308-1405` (`validate_covariance`), `:1408-1457`
  (`validate_transition_matrix`), `:1460-1499` (`validate_probability_vector`): consumed,
  untouched.
- `src/state_space_practice/switching_point_process.py:1035-1045`
  (`_ridged_newton_direction`), `:1048-1090` (`_descent_step`), `:1093-1105`
  (`_warn_newton_fallbacks`): reused by the weighted GLM M-step
  ([designs C](designs.md#c-weighted-penalised-poisson-glm-m-step)); untouched.
  `update_spike_glm_params` (`:1813-1968`) and `update_spike_glm_params_mixture`
  (`:1971-2031`) are *not* reused — see designs C for why (baseline term, scalar L2 only).
- `src/state_space_practice/switching_kalman.py:2063-2071` (`minimum_state_occupancy`),
  `:2074-2110` (`warn_low_occupancy_states`): reused for the low-occupancy map gate;
  `:2275-2287` (discrete-transition MAP and initial-probability update) is the pattern the
  transition M-step mirrors ([designs E](designs.md#e-transition-and-initial-state-m-step-occupancy-ordering)).
- `src/state_space_practice/contingency_belief.py:200-222` (`get_transition_prior`):
  reused for the Dirichlet pseudo-counts. Phase 1b consumes the shared `discrete_transitions` primitive, extracted
  from the contingency-belief softmax and optimizer helpers. Their original
  contingency-belief imports remain available.
- `src/state_space_practice/point_process_kalman.py:589-610` (`_safe_expected_count`):
  a legacy-model safeguard. The multi-map model uses its own unclipped Poisson
  objective with matching derivatives and finite-result/line-search checks.
  `BlockDiagonalStructure`
  (`:148-200`) / `BlockDiagonalCovariance` (`:216-368`) are only discussed in the drift
  sketch ([designs K](designs.md#k-slow-per-map-drift--sketch-not-scheduled)); untouched.
- `src/state_space_practice/place_field_model.py:79-157` (`build_2d_spline_basis`),
  `:160-190` (`evaluate_basis`): the spline basis the model accepts (via the caller);
  `:652-821` (`_fit_stationary_glm`) is the K = 1 parity reference; `:550-565`
  (`_check_fitted` / `NotFittedError`), `:852-862` (`_max_log_count`), `:1886-1979`
  (`score`), `:2005-2049` (`n_free_params`, `bic`) are the API conventions mirrored. Untouched.
- `src/state_space_practice/graph_place_field.py` (`GraphBasis`, `graph_design_matrix`):
  the graph basis the model accepts; recheck historical line references after the
  graph-place-field merge. Phase 1 requires a contiguous fully observed interval.
  Phase 2 retains invalid-position bins with all neural emissions masked. Never drop
  interior invalid rows and treat the remaining bins as adjacent. The existing graph
  estimator is a drift comparator subject to phase 3's mask/boundary compatibility gate.
- `src/state_space_practice/em_driver.py:58-77` (`run_em`): the EM loop, with default
  rollback policy (exact EM). `src/state_space_practice/sgd_fitting.py:354-373`
  (`SGDFittableMixin` protocol), `:384-397` (`_prepare_sgd_data`), `:506-535` (`fit_sgd`),
  `:719-721` (history/convergence storage): the SGD path.
- `src/state_space_practice/parameter_transforms.py:157` (`UNCONSTRAINED`), `:225-252`
  (`STOCHASTIC_ROW`): SGD parameter transforms.
- `src/state_space_practice/simulate_data.py:138-166` — the lawnmower trajectory block of
  `simulate_2d_moving_place_field` is lifted into a private helper and reused by the new
  `simulate_multi_map_session`; the function's output must stay bit-identical (baseline
  capture task in phase 1).
- `src/state_space_practice/__init__.py:35-53` (`_LAZY_API`), `:55-76` (`__all__`),
  `:78-100` (`TYPE_CHECKING` imports): register `MultiMapPlaceFieldModel`.
  `tests/test_package.py:36-46` then covers the export automatically.
- `pyproject.toml` (`[tool.mypy] files`) covers the whole source package, including
  `multi_map_place_field.py`. `CHANGELOG.md` and `README.md` contain the delivered
  model, simulator and HMM-helper entries.
- Tests reused: `tests/oracles.py:437-442` (`_logsumexp`), `tests/test_oracle_switching_point_process.py:125-126,238-261`
  (path-enumeration pattern), `tests/recovery_helpers.py:28-60,68-86`
  (`state_segmentation_accuracy`, `assert_ll_improves`, `assert_ll_monotonic`),
  `tests/test_invariances.py:82-88` (`_close`) and `:1130-1205` (state-relabelling
  pattern), `tests/test_sbc_ranks.py:60-71` (rank/chi-square helpers as the model for a
  discrete calibration check), `tests/conftest.py:143` (automatic `slow` marking of tests
  that call `.fit(`; `:68` registry for fitting hidden in helpers).

## Scope and dependency policy

### Goals

- `MultiMapPlaceFieldModel(n_maps, dt, ...)`: K static maps, first-order Markov map state,
  generalized EM (exact log-space forward–backward + per-(neuron, map) weighted penalised Poisson-GLM
  refits with a ridge or smoothness penalty), fitted through `run_em`; the same penalised
  objective through `SGDFittableMixin.fit_sgd`.
- Basis-agnostic: the model consumes a per-time design matrix `(n_time, n_basis)` from
  `build_2d_spline_basis` / `evaluate_basis` or `graph_design_matrix`.
  Phase 2 evaluates rows from replayable blocks for large recordings. Phase 3 tests
  topology-aware resolution and local direction/heading on complex geometries; the
  physical node count and fitted basis rank are separate scaling axes.
- Initialisation: k-means on windowed population rate-map vectors with a fixed seed;
  labels ordered by occupancy after the fit; `initial_responsibilities=` override.
- Outputs: smoothed and filtered map posteriors, pairwise posteriors, Viterbi path,
  per-map rate maps, per-transition map-switch probability, behaviour-alignment helpers
  (lagged correlation with a covariate, circular-shift null, posterior-weighted covariate
  mean per map).
- Model selection over K: `bic()` and held-out `score()`, plus `fit_over_n_maps` /
  `select_n_maps` with a parsimony tolerance.
- K = 1 reduces to the same unclipped penalised Poisson-GLM objective checked by
  an independent optimizer. Legacy stationary-GLM parity is verified in the
  ordinary-rate regime where its clipping is inactive.
- Phase 1a: stable directional fields via a shared spatial component plus
  position-dependent directional contrast, partial pooling and direction-conditioned
  predictions. Direction is observed; K counts latent maps, not travel directions.
- Phase 1b: learning- and event-dependent transitions through the recurrent
  interface, with speed as a minimal fixture/nuisance covariate. Test encounter,
  reward/error history and experience effects with valid information cutoffs.
- Phase 2: shared static maps across visits/sessions with per-neuron masks, independent
  initial map draws at sequence boundaries, common cell/spatial axes and bounded memory.
  Add disk-backed input/output, neuron/time batching, exact checkpointed HMM smoothing,
  streamed GLM updates and restartability; measure full fixed-K fits on thousands of
  units on a 24 GB GPU and an A100. Session batching alone is insufficient.
- Phase 3: nondirectional, stable directional, evolving directional, drifting and
  switching comparisons, including a small K=1 directional-evolution prototype
  and a low-dimensional fixed-K joint drift/switching reference.
  Use blocked model selection, later-visit prediction of held-out neurons, behavior/
  registration controls and recurrence/occupancy summaries. Predictive performance
  is primary; BIC is supplementary and near-tied K values remain unresolved.
- Phase 4: a capped Bayesian library prototype with posterior count uncertainty,
  prior/capacity sensitivity, field uncertainty and the joint drift/count comparison;
  then sequential discovery versus
  reactivation. Preserve dormant identities and distinguish map usage, observed
  repertoire and first supported expression from biological availability/birth/loss.
- Sampling and manipulations: per-map position/direction support, shared-support remapping versus
  first-visit prediction, proper-prior field uncertainty and a small changing-geometry
  prototype. The current plug-in map weights and fixed graph basis do not already
  implement these first-visit/barrier capabilities.

### Non-Goals

- No production joint switching/within-map drift inference. Phase 3's small K=1
  evolving-directionality and fixed-K joint comparators are scheduled; the full hybrid
  remains deferred below and in [designs K](designs.md#k-slow-per-map-drift--sketch-not-scheduled).
- No represented-position switching (`docs/plans/2026-04-05-ca1-represented-state-switching.md`).
- No semi-Markov / explicit dwell-time distributions, hierarchical session-level map
  priors, automated cell registration or inferred transitions during overnight gaps.
  Observation masks and multi-session adapters are scheduled in phase 2; they are not
  part of phase 1.
- No production joint learning/neural inference, indefinite online map creation,
  explicit biological birth/death model or online SR learning. Phase 3's directional,
  visit-level, geometry and uncertainty prototypes and phase 4's capped-library
  discovery experiment do not add those broader production models.
- No change to `PlaceFieldModel`, `switching_point_process.py` solvers, or
  `contingency_belief.py`; helpers are imported, not modified.
- No model plotting API; smoke and comparison scripts plot inline.
- No automatic K selection inside the phase-1 `fit`; phase 4 is a separate prototype.

### Dependency policy

No new runtime dependencies: `scikit-learn` (k-means) is already required
(`pyproject.toml` `dependencies`, used lazily at `oscillator_models.py:687`), and the
graph basis stays behind the existing `spatial` extra. Sibling plans this one touches
(link, don't restate):

- `docs/plans/recurrent-switching-transitions/` — phase 1b consumes its phase-1
  `transition_covariates=` / `transition_weights=` interface. Phase 1 designs the
  transition input as "a `(K, K)` matrix or a `(n_time - 1, K, K)` stack"
  ([contract](shared-contracts.md#hmm-forward-backward)) so plugging it in is additive.
  **Dependency decision (2026-10-13):** the user approved extracting the shared
  primitive and Viterbi support first; full switching-family integration remains
  in the sibling plan. No upstream merge is claimed.
- `docs/plans/masks-and-multi-sequence/` — shared mask/sequence contracts and helpers
  gate phase 2; the multi-map adapter is implemented here, not by that sibling plan.
  Its phase 5 gates the multi-session `PlaceFieldModel` comparison in phase 3.
  Phase 1 uses contiguous fully observed intervals until these adapters land.
- `docs/plans/2026-04-03-cross-session-drift.md` — validated elapsed-time drift is a
  comparator for cross-day drift-versus-switching claims. Independent within-session
  drift fits cannot stand in for it. Reconcile its summary uncertainty and missing-cell
  handling before use; see that plan's long-recording integration gate.
- `docs/plans/2026-04-04-covariate-driven-drift.md` — gradual learning/event-associated
  change alternative. `docs/plans/2026-04-03-joint-learning-drift.md` remains a later
  prototype after independent behavior/neural tests. The SR basis is a separate
  movement-history comparison with its symmetrised control, not a requirement for
  a barrier benchmark.
- `docs/plans/identifiability-diagnostics/` — `.identifiability_report()` is the intended
  gate on K-map fits (near-identical maps, low-occupancy maps). Phase 1 exposes what it
  needs (per-map occupancy, per-map rate maps, pairwise posteriors) and does not implement
  the report.

Phase 1b is optional for basic recurrence but required for fitted within-visit
learning/event transition effects. Direct effects of behavior on firing and changes
in visited positions must still be controlled in the comparison. Reuse measured graph
validation findings when assessing drift parameters; an apparently converged optimizer
does not by itself establish identifiability.

### Deliberately not in this plan

- **Production-scale drift of all per-map coefficients.** Inference and scaling
  remain unresolved: the GPB collapse correlates a neuron's weights across maps
  (block-diagonal only conditional on the path), and the exact-vs-approximate choice has no
  evidence; state-conditional covariance storage can be prohibitive
  ([designs K](designs.md#k-slow-per-map-drift--sketch-not-scheduled) has the estimates).
  **Trigger to plan it:** (1) phase 2's masks/session support and a measured memory
  strategy are available, (2) phase 3's small joint comparison shows predictive value
  beyond matched coverage, sampling and behavioral controls, and (3) tiny discrete
  path enumeration plus a validated continuous-integration reference quantifies
  error for full-covariance GPB1 and block-GPB. Freezing inactive maps changes the
  generative model and needs its own sensitivity analysis. GPB1 is itself approximate.
  The [small joint prototype](drift-and-discrete-states.md) is scheduled before
  repertoire interpretation; it does not require prior evidence of static-map recurrence.
  A raw early/late map correlation threshold alone does not satisfy this gate.
- Effective-degrees-of-freedom BIC (`tr(H (H + P)^{-1})`) — revisit if nominal-count BIC
  under-selects K on real data relative to held-out likelihood.

## Metrics

The [simulation workstream](simulation-and-validation.md) is the shared evaluation
design from phase 1 onward. Separate numerical correctness, recovery/calibration and
robustness outside the fitted family. The controlled examples below are regression
fixtures; scientific performance requires repeated independent simulations, untouched
evaluation seeds/regimes, uncertainty on error rates, and explicit failure/ambiguity
reports. The first harness runs stable-coverage, A–B–A, drift and local-change scenarios
in complex geometry and grows with the model and the 24 GB/A100 workload ladder.

- **Exactness:** `hmm_forward_backward` and `hmm_filter` match path enumeration to
  `rtol 1e-10` (smoothed, pairwise, filtered, log-likelihood), for constant and stacked
  transitions; pairwise marginalisation identities hold to `1e-12`.
- **K = 1 parity:** weights within `rtol 1e-6` of `PlaceFieldModel._fit_stationary_glm`
  (same penalty), within `1e-4` of an independent `scipy.optimize.minimize` solution of the
  same objective; log-likelihood equals `sum(poisson.logpmf)` to `1e-12`.
- **EM:** `log_likelihood_history_` non-decreasing (tolerance `1e-8` relative);
  final unpenalised `log_likelihood_` above the one-iteration fit.
- **Recovery (simulated two-map session, full remap):** Viterbi accuracy ≥ 0.95 after
  optimal relabelling and per-map rate-map correlation with truth ≥ 0.9 for fields
  meeting the declared support screen. The user-approved Phase 1 screen requires
  ≥1 observed second and ≥2 separated visits within the planted 10 cm field width,
  with ≥5 supported fields per map. The original fixture/fit is unchanged; all
  unsupported-field scores and its unconditional failure remain in the
  [review report](../../validation/multi-map-place-fields/phase-1-review/README.md).
  This retrospective diagnostic is not a calibrated extrapolation guarantee.
  Across independent replicates, report recovery versus map
  separation with uncertainty and amplitude-sensitive rate error; do not require
  monotonic accuracy for every seed. At identical emissions, inference must reduce
  to the map prior dynamics rather than extracting map evidence from spikes.
- **Model selection:** BIC minimum and held-out-likelihood maximum both at the true K = 2
  over `{1, 2, 3}`, with the guard `LL(K=2) − LL(K=1) > 2 × (per-map parameter count) × log(n_time)`.
- **Invariances:** map relabelling, neuron relabelling and an invertible basis change
  leave the log-likelihood unchanged to `1e-12` and permute/transform posteriors to
  `1e-10`; two fits from column-permuted initial responsibilities end identical to `1e-8`
  after occupancy ordering.
- **Calibration:** at true parameters, the smoothed map posterior is calibrated on
  simulated sessions (reliability error < 0.05 per decile with ≥ 200 samples) and a
  sharpened posterior fails the same check (power guard).
- **SGD:** on a small problem `fit_sgd` reaches the EM objective within `1e-3` relative.
- **Runtime:** affected Phase 1 checks, including slow fitting tests, run in under
  60 s on the recorded CPU; the final 94-test run takes 24.19 s. The broad fast
  suite has no regression (2,650 passed, one skipped, 181.70 s). The user approved
  tracking the repository-wide one-minute target separately; no tests were
  reclassified or removed to meet timing. The simulated two-map recovery fit
  (8 neurons, 15,000 bins, 49 basis functions) takes 1.80 s including compilation;
  the audit process peaks at 673.1 MiB host RSS including its oracle diagnostic.
  This is only a reference measurement.
  Phase 2's [population/chronic workload ladder](complex-environments-and-scale.md#workload-ladder-and-acceptance-evidence)
  measures full fitting/scoring, GPU and host memory, disk/I/O and compile time.
  Thousand-unit capacity on 24 GB hardware and A100 throughput are separate gates.
- **Real data (script, not test):** on the J16 session the switch probability–speed
  correlation is reported with a circular-shift null and a BIC table over K. This is
  a single-session smoke check; the chronic scientific gate is phase 3's later-visit
  prediction under competing models and controls. Report an unmet data gate explicitly.
- **Long-recording semantics:** masked/batched likelihood and sufficient-statistic
  identities, padding invariance, no cross-session transition, and masked-neuron versus
  zero-count distinction; see phase 2's validation table.
- **Scientific comparison:** multi-seed simulations measure false recurrence under
  smooth drift/gain changes and sensitivity to true returns. Real-data results report
  animal/session-level uncertainty, convergence/seed sensitivity and compute cost.
- **New-space/manipulation gates:** stationary fields with expanding coverage and late
  first visits must be tested for false remapping. Report predictive calibration by
  support stratum, geometry invariance, zero-overlap non-identifiability and strict
  score-before-update behavior; see [sampling and barriers](sampling-and-barriers.md).

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Label switching across fits / seeds makes maps incomparable | Deterministic occupancy ordering for each completed fit; `find_permutation` in tests. Phase 4 separately aligns persistent identities on supported fields and reports ambiguity; occupancy rank cannot track identity over time. |
| A map collapses to near-zero occupancy during EM (degenerate M-step) | Occupancy gate keeps that map's previous weights and logs which maps are underoccupied; a transition row keeps its previous value when its expected mass and prior mass are zero. |
| Poor k-means initialisation on real data (windows too short, sparse spiking) | `init_window_bins` and `seed` are parameters; `initial_responsibilities=` lets the user seed from anything (e.g. lap labels); k-means quality test on planted maps. |
| EM and SGD optimise different objectives, so `fit` and `fit_sgd` disagree | One `_log_prior` term shared by the EM objective and the SGD loss (pattern of `switching_point_process._sgd_loss_fn`). |
| Extreme rates overflow the Poisson objective or produce inconsistent derivatives | The implemented objective is unclipped with matching derivatives; line search rejects overflowing trials, nonfinite evidence fails explicitly, and failed EM refits restore the previous fitted state. |
| Materialising `(n_time, n_neurons, n_maps)` expected counts blows memory | Likelihood evaluation batches time and neurons and stores `(n_time, n_maps)` emissions; exact repeated rows can reuse rate tables. Full inputs and HMM posteriors remain resident in the reference model. |
| Full inputs, HMM posteriors, initialization or optimizer temporaries exceed chronic memory budgets | Phase 2 adds replayable disk-backed blocks, exact message checkpoints, streamed statistics and optional disk posterior output; measure the whole fit, not only emissions. |
| A low-rank graph basis blurs fields across complex branches or cannot resolve narrow passages | Benchmark physical resolution versus basis rank; validate local/multiresolution alternatives where needed. Direction coding is local to the geometry. |
| Nominal BIC ignores shrinkage and HMM-mixture regularity limits | BIC uses unpenalized evidence with nominal counts; document its limits and the parsimony tolerance. Phase 3 uses blocked predictive performance as the primary criterion. |
| Behaviour-correlation false positives from autocorrelated switch probability | Circular-shift null preserves autocorrelation; 1b tests the relationship as a parameter. |
| Smooth drift, behavioral gains or unit instability produce apparent maps | Phase 3 compares drift and nuisance-covariate/gain controls, uses held-out target neurons and varies cell-quality/matching thresholds. |
| Stable or developing directional fields are split into extra maps | Phase 1a models spatially varying directional contrasts; phase 3 compares evolving directionality within K=1 and matches position/direction support. |
| A fitted count or first supported expression is mistaken for the biological repertoire | Phase 4 reports count/prior/capacity uncertainty, retains dormant maps, tests later predictions and separates discovery from birth/loss. |
| A sticky prior turns drift into long-lived staircase states | Joint drift/switching prototype before repertoire claims; compare counts and predictions across drift scale/rank, persistence and concentration, and report unresolved tradeoffs. |
| Missing cells or tracking gaps look like silence or instantaneous transitions | Explicit per-entry masks, preserved interior time bins and independent visit/session boundaries in phase 2. |
| A newly visited high-rate region looks like field formation or a new map | Zero exposure is unknown; compare shared support and first-visit prediction separately, with weight uncertainty and stationary-coverage controls. |
| A changed graph or barrier creates apparent changes in coefficients | Stable physical coordinates, explicit connectivity and distribution-aware basis transforms; compare predicted fields, never unmatched coefficients. |
| Learning appears to precede remapping because future outcomes enter predictors | Availability timestamps, filtered estimates, behavior-only learning fits and held-out event repetitions. |
| Map labels appear to recur only because they were reordered independently per day | Fit shared maps; order once globally; freeze labels on later visits and report cell-overlap support. |
| Lifting the trajectory helper changes `simulate_2d_moving_place_field` | Baseline capture before, byte-equality after, and a pinned test on seeded values. |

## Rollout Strategy

All at once per phase, purely additive: a new module, new `utils` functions, a new
simulator, a lazy export. No existing public behaviour changes, so no deprecation window.
Phase 1b lands separately after the approved shared-prerequisite extraction; `fit(...,
transition_covariates=None)` defaults preserve phase-1 behaviour exactly.
The chronic-recording path is phase 1 → phase 1a → phase 2 → phase 3 → phase 4.
Phase 2's mask work can proceed alongside 1a, with directional sequence integration
required before the comparison. Phase 1b can land separately and is required only for
fitted learning/event transition effects. Phase 3 tests developing directionality
and a small joint drift/switching model before phase 4's repertoire interpretation.
Phase 4 validates the capped library and repeats its count comparison with drift
allowed before sequential discovery. Both analysis phases can
conclude that evidence is insufficient; completion does not require finding maps.

## Open Questions

Items 1–5 record implemented choices; later items retain follow-on design questions.

1. **What `fit` returns / what `log_likelihood_history_` means.** Implemented:
   `fit` returns the model and `fit_sgd` returns its objective history. The history
   records the *penalised* objective (marginal LL + log prior), because that is the
   quantity `run_em`'s monotonicity and rollback checks are valid for and it is what the
   SGD mixin already stores under that name (`sgd_fitting.py:719`); `log_likelihood_` holds
   the unpenalised marginal LL. Documented in the class docstring and the
   [model contract](shared-contracts.md#model-attributes).
2. **BIC parameter count with a penalty.** Implemented: nominal count (documented as
   conservative). Effective-df variant deferred — see "Deliberately not in this plan".
3. **Initial map distribution for `score()` on a held-out segment.** Implemented: the
   fitted `init_map_prob_` by default, with an explicit `initial_probs` continuation
   override. Alternative: the stationary
   distribution of `transition_matrix_`. Revisit if held-out scores are visibly sensitive on
   the real-data smoke script.
4. **k-means features.** Implemented: ridge least-squares projection of counts onto the
   basis per window, z-scored (basis-agnostic). Low et al. clustered position-binned rate
   maps; if the projection initialises poorly on real data, add an occupancy-normalised
   binned-rate-map feature as an option.
5. **Newton steps per M-step.** Implemented: `max_newton_iter=40` by default in
   `fit`, with convergence/stall diagnostics and line-search rejection of overflowing
   trials under the unclipped objective. The K=1 legacy-parity test explicitly uses
   15 steps. Generalized EM retains objective-decrease rollback.
6. **Drift follow-on.** Small [joint comparison](drift-and-discrete-states.md) in
   phase 3; production-scale inference remains gated in
   [designs K](designs.md#k-slow-per-map-drift--sketch-not-scheduled).
7. **Phase 1b parametrisation.** Resolved: centered softmax with the last map
   as reference and shared feature-first weights `(F,K,K-1)`. The shared M-step
   uses mean-log smoothing and edge-count-scaled L2. Display-label sorting
   preserves the original penalty reference.
8. **Unknown/changing K.** Decided sequence: fixed-K blocked/joint drift comparison,
   capped Bayesian count uncertainty with drift sensitivity, then sequential
   recruitment/reactivation. The
   [phase-4 prototype](phase-4-unknown-map-repertoire.md) owns inference calibration,
   capacity choice and persistent identities; birth/death and indefinite growth
   require separate evidence and design.
9. **Directional fields.** Begin with a bidirectional shared-plus-contrast adapter;
   test K=1 directional evolution across experience in phase 3. A small local
   edge-direction/circular-heading adapter is scheduled for the complex-environment
   comparison; unrestricted heading models and full-rank K-map drift remain follow-ons.
   The small low-rank joint comparison precedes repertoire interpretation.
10. **Scale and geometry.** Thousands of simultaneous units, 24 GB GPUs and A100s are
    user targets. Recorded duration/day count, host-memory and turnaround budgets
    remain open; use the labelled provisional workload ladder in the
    [scale design](complex-environments-and-scale.md). Verify fixed-K scale first,
    then the approximations needed for matched drift/local-change comparisons.

## Estimated Effort

- `multi_map_place_field.py`: ~700 LOC (class ~350, GLM M-step ~120, k-means ~60,
  helpers ~120, model selection ~50).
- `utils.py` additions: ~130 LOC. `simulate_data.py` additions: ~140 LOC (helper lift +
  simulator + Gaussian rate helper).
- Tests: ~900 LOC across `test_multi_map_place_field.py` (new), `test_utils.py`,
  `test_invariances.py`, `test_simulate_data.py`.
- Docs/registration: ~40 LOC (`__init__`, `pyproject`, CHANGELOG, README). Smoke script
  ~150 LOC.
- Phase 1b: ~200 LOC source, ~250 LOC tests.
- These estimates cover the original phases 1/1b only. Scope 1a and phases 2–4
  after the helper/data audit; include directional designs, multi-session memory,
  out-of-core data/optimization, complex-geometry resolution, comparison runtime
  and Bayesian prototype costs in that estimate.
