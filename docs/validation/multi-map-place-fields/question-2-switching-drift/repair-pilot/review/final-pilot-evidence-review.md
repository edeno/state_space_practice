# Independent repair-pilot evidence review

**The frozen pilot is valid; the fixed candidate does not pass numerical qualification.** Its optimization step succeeds on the selected retained failures, but importance sampling remains inadequate. The full four-family development recording is therefore not admitted. This is development reuse of selected failures, not new scientific confirmation or a complete Question 2 repair.

I inspected source, focused controls and saved evidence only. No reviewer objective evaluations, model fits, diagnostic replays, new draws or parameter changes were made.

## Verified outcomes

All six normalizers finish their optimization and sampling paths. Every one of the twelve requested starts passes the declared positive-curvature and strict covariance-scaled residual checks, independently of SciPy's success flag. The former indefinite second return-A start takes nine trust-region iterations; the corresponding AB start takes eight. All eight fallback histories stay within the declared fifty-iteration bound. No failed start is dropped to obtain a result.

| Retained development case | Prediction seed | A ESS | AB ESS | Prediction qualification |
| --- | --- | --- | --- | --- |
| Pure switching / former curvature failure | 71 | 5.803 | 170.689 | Fails A ESS |
| Pure drift / original low-ESS failure | 71 | 9.337 | 1.056 | Fails A and AB ESS |
| Pure drift / original low-ESS failure | 1071 | 17.553 | 2.505 | Fails AB ESS |

The threshold remains sixteen out of 512 draws for each integral. All three predictions fail numerical qualification even though optimization now completes. The fixed Gaussian/Student-t mixture is not a demonstrated sampling repair. In the drift AB integrals, the largest normalized weight remains 97.32% for one seed and 62.36% for the other. A Student-t draw dominates the latter estimate, showing that the added component can reach a high-weight region; this still does not provide adequate effective sampling or establish global mode coverage.

## Integrity and density checks

All six NPZ hashes match their traces. Saved references match the original fitted-parameter digests, and both historical journal bytes match immutable archive commit `bab4af0`. The old source identity is kept separate from the new frozen candidate runtime. Every runtime source guard and fitted-parameter guard passes. The unchanged target, prior correction, field fitting and trajectory kernels were also checked by AST against the archived implementation before replay.

I independently reconstructed all Gaussian, Student-t and defensive-prior component densities from saved means, covariance factors and samples. The Student-t scale is 0.75 times the corresponding Gaussian covariance with eight degrees of freedom, so the covariance convention matches the declaration. The independently computed complete log-mixture density agrees within 1.32e-10. Stored component summation, normalized mixture probabilities, importance log weights, normalized weights and log normalizers agree exactly; independent ESS summation agrees to floating-point roundoff. All retained component covariances are positive and imply final Hessian eigenvalues above the unchanged threshold. Detailed checks are in `raw-pilot-array-checks.json`.

These checks show that this observed failure is not a missing Student-t normalization constant, omitted proposal component or silently accepted nonstationary endpoint. They do not establish that the proposal covers the entire target, that all modes were found or that a different untested proposal would work. The candidate remains opt-in and experimental; the legacy default was not changed.

## Budget and decision

The two cold processes cost 14.91576 and 21.51044 seconds, totaling 36.42619 seconds within the 180-second pilot ceiling. Actual spending is now 598.45715 of the original 900 active-run seconds, leaving 301.54285 seconds. There are no stage caps, training refits, automatic retries or Breeze dispatches. Resource receipt sums and combined arithmetic match.

The numerical gate fails, so remaining budget is not a reason to launch the conditional development recording or tune another proposal. No full four-family development or fresh confirmation is admitted by this evidence. The original scientific comparisons remain unresolved. The report and plan status should preserve this distinction and retain the useful optimizer result without claiming a completed integration fix.

The final source, controls, arrays, resources and documentation are bound by `final-pilot-evidence-review-receipt.json`. Sixty-one distinct affected checks passed before experimental execution, as recorded in the source/control receipt.
