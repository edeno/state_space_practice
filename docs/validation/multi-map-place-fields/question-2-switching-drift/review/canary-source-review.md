# Question 2 numerical-canary review

**Pass for one development-only local canary, capped externally at 180 seconds.** This review does not admit a full mechanism matrix or declare numerical qualification complete.

The reviewer inspected the measured-only split, training-only warm-start and deformation construction, proper-prior field/drift integration, A/AB instrumentation, failure preservation and source guards. Shared population amplitudes within each map permit conditioning-neuron activity to inform held-out-neuron drift. Separate per-map amplitudes retain uncertainty for dormant maps. The resulting joint reference has 148 training and 156 prediction coordinates.

Independent checks passed four existing quadrature, posterior-correction, q=0 nesting and derivative tests in 11.68 seconds; one exact sequential/parallel density/gradient/Hessian test in 11.20 seconds; and ten no-fit canary guard tests in 1.25 seconds. These are focused numerical controls, not an empirical mechanism-discrimination study.

The canary uses only development seed4100: training visits0–3 and validation visits4–5. Heldout visits6–7 counts are not scored or hashed. It performs one joint-family integrated A→B prediction, retaining full field uncertainty and future drift innovations. The normalizer wrapper changes no arguments or objectives and restores the original helper even on failure. Both normalizer outcomes, ESS, numerical error, source identity and failed phase remain visible.

A successful probe would establish affordability and numerical behavior for this single call. It would not establish both-fold stability, independent Monte Carlo replication, common map-qualified scientific support, discrimination among the four requested mechanisms or resolution of the earlier larger predictive-proposal failure. The complete comparison must await the observed outcome and a whole-record runtime forecast. No additional recording fit or breeze operation was performed; tiny model fits occur only inside the existing numerical test fixtures.
