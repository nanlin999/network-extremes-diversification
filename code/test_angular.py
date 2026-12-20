"""Check the angular estimator on synthetic MRV fields where the answer is known (no real data).

Field on 4 tracts (home = 0): S = R * theta + noise, R Pareto(alpha), theta from a known law on the
max-norm sphere; exact values come from averaging over a large separate theta sample (Proposition 1).
The estimator uses the 'target' radius, a different norm from the generating one; the ratios do not
depend on the norm, which is part of what is checked.
Output: out/test_angular.json
"""
import json, time
from pathlib import Path
import numpy as np
import angular as A

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261215)
t0 = time.time()
w = np.array([0.9, 0.05, 0.03, 0.02])


def angles(m, mode):
    if mode == "comonotone":
        return np.ones((m, 4))
    if mode == "independent":
        th = np.zeros((m, 4)); th[np.arange(m), rng.integers(0, 4, m)] = 1.0; return th
    th = rng.uniform(0.2, 1.0, (m, 4)); th /= th.max(1, keepdims=True)
    ind = rng.random(m) < 0.5; th[ind] = angles(int(ind.sum()), "independent"); return th


def exact(mode, alpha):
    th = angles(2_000_000, mode)
    den = np.mean(th[:, 0] ** alpha)
    offmin = th[:, 1:].min(1)
    return {"kappa": np.mean((th @ w) ** alpha) / den,
            "ind": np.mean((w ** alpha * th ** alpha).sum(1)) / den,
            "red": np.mean((w[0] * th[:, 0] + (1 - w[0]) * offmin) ** alpha) / den,
            "evac": np.mean(np.minimum(th[:, 0], offmin) ** alpha) / den}


out = {}
T = 2_000_000
for alpha in (2.0, 3.3):
    for mode in ("comonotone", "mixed", "independent"):
        R = rng.random(T) ** (-1 / alpha)
        S = (R[:, None] * angles(T, mode) + 0.1 * rng.exponential(1.0, (T, 4))).T
        tt = A.routine_terms(S, w, 0, K=4000)
        tt[f"ind_{alpha}"] = A.ind_term(tt["theta"], w, alpha)
        est = A.estimates(tt, alpha, k=2000)
        ex = exact(mode, alpha)
        out[f"alpha{alpha}_{mode}"] = {
            "kappa": [round(ex["kappa"], 4), round(est["lin"], 4)],
            "kappa_ind": [round(ex["ind"], 4), round(est["ind"], 4)],
            "sync_share": [round(1 - ex["ind"] / ex["kappa"], 4), round(1 - est["ind"] / est["lin"], 4)],
            "kappa_redirect": [round(ex["red"], 4), round(est["red"], 4)],
            "kappa_evac": [round(ex["evac"], 4), round(est["evac"], 4)]}
out["format"] = "[exact, estimate], k = 2000 of T = 2e6"
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(ROOT / "out/test_angular.json", "w"), indent=1)
for kk, v in out.items():
    print(kk, v)
