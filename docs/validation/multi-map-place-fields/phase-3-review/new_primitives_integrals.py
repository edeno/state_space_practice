"""Independent K=3 enumeration/quadrature controls; no fitting or model selection."""

# ruff: noqa: E402 -- Configure JAX precision before importing package modules.
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import json
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp
from scipy.stats import norm, poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import FieldDriftReference


@lru_cache(None)
def moment(total, bins, dt):
    return quad(
        lambda w: norm.pdf(w) * np.exp(total * w - dt * bins * np.exp(w)),
        -12,
        12,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]


def exact(train, query, mask, A, pi):
    N = train.shape[1]
    k = len(pi)
    vals = []
    for p in product(range(k), repeat=len(train)):
        pp = pi[p[0]] * np.prod([A[p[t - 1], p[t]] for t in range(1, len(p))])
        for q in product(range(k), repeat=len(query)):
            pq = pi[q[0]] * np.prod([A[q[t - 1], q[t]] for t in range(1, len(q))])
            value = np.log(pp * pq)
            for n in range(N):
                for s in range(k):
                    sel = np.array(p) == s
                    other = (np.array(q) == s) & mask[:, n]
                    total = int(train[sel, n].sum() + query[other, n].sum())
                    bins = int(sel.sum() + other.sum())
                    value += np.log(moment(total, bins, 0.2))
            value += float(
                (train * np.log(0.2) - gammaln(train + 1)).sum()
                + np.where(mask, query * np.log(0.2) - gammaln(query + 1), 0).sum()
            )
            vals.append(value)
    return logsumexp(vals)


y = np.array([[0, 1], [1, 0]])
qy = np.array([[2, 1], [0, 1]])
z = np.ones((2, 1))
A = np.array([[0.8, 0.15, 0.05], [0.1, 0.75, 0.15], [0.15, 0.1, 0.75]])
pi = np.array([0.5, 0.3, 0.2])
model = MultiMapPlaceFieldModel.from_parameters(
    np.log([[[0.7, 2.0, 4.0]], [[1.5, 0.6, 3.0]]]), A, pi, 0.2
)
train = ComparisonVisits((z,), (y,), (np.ones(y.shape, bool),), 0.2, np.array([0.0]))
query = ComparisonVisits((z,), (qy,), (np.ones(qy.shape, bool),), 0.2, np.array([2.0]))
ref = FieldDriftReference.fit(train, model, precision=np.eye(1))
tm = np.array([[False, False], [False, True]])
ma = np.c_[np.ones(2, bool), np.zeros(2, bool)]
mu = ma | tm
oracle = exact(y, qy, mu, A, pi) - exact(y, qy, ma, A, pi)
pred = ref.predict(
    query,
    (0,),
    (1,),
    target_masks=(tm,),
    draws=4096,
    seed=2460,
    collect_state_probabilities=True,
)
results = [
    dict(
        case="K3 restricted conditional static",
        exact=oracle,
        estimated=pred.log_likelihood,
        error=pred.log_likelihood - oracle,
        se=pred.monte_carlo_se,
        ess_a=pred.ess_conditioning,
        ess_ab=pred.ess_joint,
        ambiguous=pred.label_ambiguous_mass,
        resolved=pred.resolved,
    )
]
# K3 with a map0-only future innovation; scalar pair integrals independently
# separate the remaining field priors after enumerating train/query state labels.
y1 = np.array([[1]])
q1 = np.array([[2]])
m1 = np.ones((1, 1), bool)
z1 = np.ones((1, 1))
base = MultiMapPlaceFieldModel.from_parameters(np.log([[[0.7, 2.0, 4.0]]]), A, pi, 0.2)
t = ComparisonVisits((z1,), (y1,), (m1,), 0.2, np.array([0.0]))
q = ComparisonVisits((z1,), (q1,), (m1,), 0.2, np.array([3.0]))
modes = np.zeros((1, 1, 3, 1))
modes[0, 0, 0, 0] = 1.0
drift = FieldDriftReference.fit(t, base, precision=np.eye(1), modes=modes, q=0.1)
x, w = hermgauss(90)
x = np.sqrt(2) * x
w = w / np.sqrt(np.pi)
vals = []
for a in range(3):
    for b in range(3):
        value = pi[a] * pi[b]
        for s in range(3):
            if s == 0:
                lt = (
                    poisson.pmf(1, 0.2 * np.exp(x))[:, None]
                    if a == 0
                    else np.ones((len(x), 1))
                )
                lq = (
                    poisson.pmf(2, 0.2 * np.exp(x[:, None] + np.sqrt(0.3) * x[None]))
                    if b == 0
                    else np.ones((len(x), len(x)))
                )
                value *= float(np.sum(w[:, None] * w[None] * lt * lq))
            else:
                total = int(a == s) + 2 * int(b == s)
                bins = int(a == s) + int(b == s)
                value *= moment(total, bins, 0.2) * (0.2**total) / (2 if b == s else 1)
        vals.append(value)
normtrain = moment(1, 1, 0.2) * 0.2
oracle2 = np.log(sum(vals) / normtrain)
p = drift.predict(q, (), (0,), draws=4096, seed=2470)
results.append(
    dict(
        case="K3 map0-only future drift",
        exact=oracle2,
        estimated=p.log_likelihood,
        error=p.log_likelihood - oracle2,
        se=p.monte_carlo_se,
        ess_a=p.ess_conditioning,
        ess_ab=p.ess_joint,
        resolved=p.resolved,
    )
)
print(json.dumps(results, indent=2))
Path(__file__).with_name("new-primitives-integrals.json").write_text(
    json.dumps(results, indent=2) + "\n"
)
