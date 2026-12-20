"""Monte Carlo check of Propositions 1-4 (theory/propositions.tex). Synthetic data only.

Field: S = R * theta + N on 3 tracts (home = tract 0), where R is Pareto(alpha) (P(R > r) = r^-alpha,
r >= 1), theta is an angle on the max-norm sphere, and N is light-tailed noise (Exp(1)) that makes the
results asymptotic rather than exact. Formulas are evaluated by averaging over a separate theta sample.
Output: out/check_props.json
"""
import json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261214)
N = 20_000_000
t0 = time.time()


def angles(m, mode):
    """Symmetric angle laws on {theta >= 0, max theta = 1} in 3 dimensions."""
    if mode == "comonotone":
        return np.ones((m, 3))
    if mode == "independent":
        th = np.zeros((m, 3)); th[np.arange(m), rng.integers(0, 3, m)] = 1.0; return th
    if mode == "mixed":            # half near-comonotone with jitter, half on single axes
        th = rng.uniform(0.3, 1.0, (m, 3)); th /= th.max(1, keepdims=True)
        ind = rng.random(m) < 0.5
        th[ind] = angles(ind.sum(), "independent"); return th
    raise ValueError(mode)


def field(alpha, mode, m=N, noise=1.0):
    R = rng.random(m) ** (-1 / alpha)
    return R[:, None] * angles(m, mode) + noise * rng.exponential(1.0, (m, 3))


def emp_kappa(S, w, x):
    return float(np.mean(S @ w > x) / np.mean(S[:, 0] > x))


w = np.array([0.9, 0.06, 0.04])
out = {}

# P1(a), P2(b,c): kappa formula and bounds under equal tails ---------------------------------------
for alpha in (2.0, 3.3):
    for mode in ("comonotone", "mixed", "independent"):
        S = field(alpha, mode)
        th = angles(2_000_000, mode)
        formula = float(np.mean((th @ w) ** alpha) / np.mean(th[:, 0] ** alpha))
        x = np.quantile(S[:, 0], 1 - 2e-4)
        out[f"P1_kappa_alpha{alpha}_{mode}"] = {
            "formula": round(formula, 4), "empirical_at_p2e-4": round(emp_kappa(S, w, x), 4),
            "lower_bound_sum_w_alpha": round(float(np.sum(w ** alpha)), 4), "upper_bound": 1.0}
        if mode == "mixed":
            # P1(b) return-level ratio -> kappa^(1/alpha)
            p = 2e-4
            out[f"P1b_return_ratio_alpha{alpha}"] = {
                "kappa^(1/alpha)": round(formula ** (1 / alpha), 4),
                "empirical_q_ratio": round(float(np.quantile(S @ w, 1 - p) / np.quantile(S[:, 0], 1 - p)), 4)}
            # P1(c) induced joint tail between residents of tract 0 and tract 1 (routine w2)
            w2 = np.array([0.05, 0.9, 0.05])
            a1, a2 = np.mean((th @ w) ** alpha), np.mean((th @ w2) ** alpha)
            chi_f = float(np.mean(np.minimum((th @ w) ** alpha / a1, (th @ w2) ** alpha / a2)))
            E1, E2 = S @ w, S @ w2
            q1, q2 = np.quantile(E1, 1 - p), np.quantile(E2, 1 - p)
            out[f"P1c_chiE_alpha{alpha}"] = {"formula": round(chi_f, 4),
                                             "empirical": round(float(np.mean((E1 > q1) & (E2 > q2)) / p), 4)}
        del S

# P3: heterogeneous indices (no MRV), independent tracts ---------------------------------------
def pareto(a, m=N):
    return rng.random(m) ** (-1 / a)

home, d1, d2 = pareto(3.3), pareto(2.0), pareto(3.3)          # destination 1 has a heavier tail
S = np.c_[home, d1, d2]
out["P3c_harm_kappa_by_level"] = {f"p={p}": round(emp_kappa(S, w, np.quantile(home, 1 - p)), 3)
                                  for p in (1e-2, 1e-3, 1e-4, 1e-5)}
home, d1, d2 = pareto(2.0), pareto(3.3), pareto(3.3)          # home has the heaviest tail
S = np.c_[home, d1, d2]
out["P3d_home_heaviest"] = {"limit_w_ii^alpha_i": round(0.9 ** 2.0, 4),
                            **{f"p={p}": round(emp_kappa(S, w, np.quantile(home, 1 - p)), 4)
                               for p in (1e-3, 1e-4, 1e-5)}}

# P4(c): pattern-dependent avoidance (all time in the least smoky feasible tract) ------------------
alpha = 3.3
S = field(alpha, "mixed"); th = angles(2_000_000, "mixed")
E = S.min(1)                                                 # omega(theta) = e_argmin
x = np.quantile(S[:, 0], 1 - 2e-4)
out["P4_argmin_rule"] = {"formula": round(float(np.mean(th.min(1) ** alpha) / np.mean(th[:, 0] ** alpha)), 4),
                         "empirical": round(float(np.mean(E > x) / np.mean(S[:, 0] > x)), 4),
                         "note": "below the fixed-routine lower bound sum w^alpha = %.3f" % np.sum(w ** alpha)}
# Convergence of kappa(x) to its limit at alpha = 3.3: light-tailed noise slows it down ------------
for mode in ("independent", "mixed", "comonotone"):
    th = angles(2_000_000, mode)
    lim = float(np.mean((th @ w) ** 3.3) / np.mean(th[:, 0] ** 3.3))
    rec = {"limit": round(lim, 4)}
    for noise in (1.0, 0.1):
        S = field(3.3, mode, noise=noise)
        rec[f"noise{noise}"] = {f"p={p}": round(emp_kappa(S, w, np.quantile(S[:, 0], 1 - p)), 4)
                                for p in (1e-3, 1e-4, 1e-5)}
        del S
    out[f"convergence_alpha3.3_{mode}"] = rec
out["seconds"] = round(time.time() - t0, 1)
out["n_draws"] = N
json.dump(out, open(ROOT / "out/check_props.json", "w"), indent=1)
print(json.dumps(out, indent=1))
