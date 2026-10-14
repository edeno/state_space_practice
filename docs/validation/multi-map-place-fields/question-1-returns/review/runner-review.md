# Question 1 independent runner review

**Pass for a bounded 180-second local timing canary.** This is a code/protocol review, not a successful fitted-model validation or permission to expand the campaign.

The reviewer independently ran all 20 focused tests: **20 passed in 1.31 seconds**. These use fixed specified fields and mocked optimizers. They verify return versus persistence, held-out-target isolation, forced-template contrasts, support abstention, sustained segments, aligned labels, seed roles, failed-fit retention, resume identity and stable-null semantics. They do not demonstrate optimizer recovery, predictive calibration or full-recording runtime.

One finding was fixed before approval: initialization agreement previously excluded uncertain bins without requiring enough compared observations. A second start confident in only one of 200 bins could pass agreement=1. The runner now requires at least 80% jointly confident training bins as well as 90% label agreement, and the regression verifies abstention for the one-bin case.

The score preserves all conditioning-neuron observations, masks only target observations, and evaluates exact log p(A,B) minus log p(A) conditional on frozen point fields. Target spikes do not define state assignments. Forced endpoint-template comparisons share the same target observations. Real visit boundaries reset the prior. Training/validation data are identical across matched suffix arms; the stable-field null has a separate fit family. Whole-visit validation avoids imposing a within-visit switching hazard absent from training.

The stable-field null reports “no evidence for distinct training templates” only when converged models, sufficient training support and both neuron folds show insufficient held-out predictive advantage for K2. Missing fits or support produce unresolved results. This is an operational negative-control result, not proof of biological absence.

The fit-free eight-visit design audits found approximately 98.8–98.9% moving support but only 0–12.2% stationary support for the return family. Stationary conclusions must remain unresolved. The attached development audits precede the final additions of seed-role and sustained-segment gates; those additions do not alter the generator or oracle support calculation. The final reviewed runner/test hashes are recorded separately in runner-review-receipt.json.

The stable-field control contains ordinary sampling variation. The unsupported geometry label is a pipeline check, and the cell-template shuffle is an incoherence diagnostic. These do not qualify broader geometry, drift or local-mechanism claims. Field-parameter uncertainty remains outside this Question 1 demonstration.
