"""Exact negative-tail second-moment check for training-reference importance IS.

This one-coordinate zero-count proper-prior posterior has its training mode at
x=0 and curvature one in the affine reference coordinates. The implemented local
component is N(0,1.05), mixed with ten-percent N(0,1). Its normalized density is
known exactly. A positive quadratic coefficient in 2log(target)-log(proposal)
proves divergence of the importance-weight second moment as x goes to -infinity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm


def main():
    precision, exposure = 0.5, 4.0
    mode = brentq(lambda theta: -exposure * np.exp(theta) - precision * theta, -40, 20)
    curvature = precision + exposure * np.exp(mode)
    proposal_tail_variance = 1.05
    true_tail_variance = curvature / precision
    coefficient = 1 / (2 * proposal_tail_variance) - precision / curvature
    assert coefficient > 0
    records = []
    for x in (-5.0, -10.0, -20.0, -40.0, -80.0):
        theta = mode + x / np.sqrt(curvature)
        # Prior density, exact zero-count training likelihood, and affine Jacobian.
        target = (
            norm.logpdf(theta, scale=1 / np.sqrt(precision))
            - exposure * np.exp(theta)
            - 0.5 * np.log(curvature)
        )
        proposal = logsumexp(
            [
                np.log(0.9) + norm.logpdf(x, scale=np.sqrt(1.05)),
                np.log(0.1) + norm.logpdf(x),
            ]
        )
        records.append(
            dict(
                x=x,
                theta=float(theta),
                log_target=float(target),
                log_proposal=float(proposal),
                log_second_moment_integrand=float(2 * target - proposal),
            )
        )
    result = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-reference-tail-moment-20261014",
        precision=precision,
        exposure=exposure,
        training_mode=float(mode),
        training_curvature=float(curvature),
        exact_tail_variance_in_reference=float(true_tail_variance),
        largest_proposal_component_variance=proposal_tail_variance,
        required_proposal_variance_for_finite_second_moment=float(
            true_tail_variance / 2
        ),
        second_moment_quadratic_coefficient=float(coefficient),
        second_moment_is_infinite=True,
        training_normalizer_omitted="Constant only; cannot change divergence",
        negative_tail=records,
    )
    Path(__file__).with_name("tail-moment-probe.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
