# Count-observation comparator provenance and capabilities

These are explicit analysis adapters, not claims of published-code reproduction or
literature novelty. All scored observations are normalized spike-count probabilities
with identical measured nuisances, registered neurons, real visit boundaries and
training-frozen target masks. Field-parameter treatment remains separately labelled.

| Comparator | Shared population context | Cell/field-specific expression | Temporal assumption | Count adaptation and retained limitations |
| --- | --- | --- | --- | --- |
| Static/visit map reference | Shared K-state or visit-fixed context | Map-dependent fields | Within-visit HMM or visit fixed | Native Poisson/log link; exact conditional sequence likelihood at fitted weights. |
| Farhoodi et al. trial-pattern adapter | Shared within-trial context HMM | Two neuron-specific patterns marginalized once per real trial | New independent pattern draw at a supplied real boundary | Replaces fluorescence Gamma observations with Poisson/log link; omits neural autoregression; training-fitted contrasts/probabilities. Exact enumeration limited to six cells. |
| Independent/learned-group local field adapter | No required global map | Training-learned, potentially two fields per cell; low/high amplitudes | Expression persists between observed visits | Proper Poisson likelihood; training-residual groups capped at two cells/four fields; coefficients fitted at MAP. |
| History local field adapter | No required global map | Same learned fields/groups | Duration-reinforced retention on the observed-visit clock | Count-generative adaptation of history-dependent expression; no claim to reproduce published SFER fitting or its calcium-field classifier. Calendar drift alternatives are scored separately. |
| Gamma local/discount adapter | No population map | Independent registered position/behavior context rates | A shared rate draw over a scored sequence; declared visit discount process | Proper Gamma prior and exact integrated Poisson probabilities; dense/streamed parity. Never-visited contexts start a fresh prior. This is a distinct local representation, not an approximation to Gaussian log-field drift. |
| Proper-prior joint field reference | Shared K-state | Independently anchored deformation modes per map | Elapsed/experience clocks; optional coarse within-visit blocks | Training fields and innovations integrated over whole sequences. ESS/proposal/label failures abstain; dense covariance capped at 768 coordinates. |

The [Farhoodi et al. (2020) primary paper](https://papers.nips.cc/paper/2020/file/7a8b8402b2f0fc78cf726ee484a0a2b7-Paper.pdf)
defines multiple single-cell trial patterns within a population context and a
context HMM with fluorescence observations and neural history. The adapter preserves
the pattern/context distinction and uses an independent path-and-pattern fixture.
It does not inherit the paper's fluorescence likelihood or its trial clustering.

[Chen et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12884766/) model field expression
with dependence on preceding activity/history. Our explicitly specified duration
model is an alternative count-generative retention control. Published-model details
not reproduced here remain unknown for the present dataset; this benchmark cannot
establish an absence of those capabilities from the published method.

[Zheng et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11485410/) examine abrupt
field-level changes and coordinated groups. Training-learned field supports and
residual groups address that alternative; a classification/change-point count is
not substituted for a normalized held-out spike-count likelihood.

Trusted fixtures enumerate every HMM path and every once-per-trial pattern, verify
static nesting, and compare local-field visit paths against a separately written
Poisson calculation. These establish numerical correctness of the declared adapters,
not empirical reproduction of the original papers' datasets. No novelty claim passes.
