"""Check the analytic/MC truth against a very long simulation (event days only, YEARS years).

Usage: python code/sim/check_truth.py SCENARIO YEARS K   (from the project root)
Compares population means of kappa and rho from the angular estimator with large k on a long record with
the truth file sim_out/truth_<scenario>.npz. Also reports the estimate at k = 50 per 15 years (same
exceedance fraction as the study), to separate finite-level bias from truth errors.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim_lib as L
import angular as A

scen, years, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(7)
g, xy, W = L.geometry(Path.cwd() / "inputs"); n = len(g); sc = L.SCEN[scen]
Lc = L.chol_field(xy, sc["lam_km"], sc["sigma"]); c = L.scales(xy, sc["hetero"])
cols = []
for y in range(years):
    for _ in range(rng.poisson(L.MU_EVENTS * rng.gamma(2.0, 0.5))):
        D = rng.geometric(L.P_DUR); R = rng.random() ** (-1 / L.ALPHA); th = L.theta_draws(Lc, 1, rng)[0]
        for d in range(D):
            cols.append(c * R * L.Q_DECAY ** d * th)
S = np.array(cols).T                                       # n x (event days); overlaps ignored
if sc["lam"] > 0:
    S += c[:, None] * sc["lam"] ** (1 / L.ALPHA) * rng.random(S.shape) ** (-1 / L.ALPHA)
noise = rng.exponential(0.3, S.shape)
tr = np.load(Path.cwd() / f"sim_out/truth_{scen}.npz")
for label, X in (("no noise", S), ("with noise", S + noise)):
    for k in sorted({K, int(50 * years / 15), 100, 30}):
        kap = np.full(n, np.nan); ind = np.full(n, np.nan)
        for i in range(n):
            a_, b_ = W.indptr[i], W.indptr[i + 1]; J, w = W.indices[a_:b_], W.data[a_:b_]
            if J.size < 2:
                continue
            h = int(np.flatnonzero(J == i)[0])
            tt = A.routine_terms(X[J], w, h, k); tt[f"ind_{L.ALPHA}"] = A.ind_term(tt["theta"], w, L.ALPHA)
            e = A.estimates(tt, L.ALPHA, k); kap[i], ind[i] = e["lin"], e["ind"]
        ok = np.isfinite(kap) & np.isfinite(tr["rho"])
        kb, ib = kap[ok].mean(), ind[ok].mean(); tk, ti = tr["kappa"][ok].mean(), tr["kappa_ind"][ok].mean()
        print(f"{scen} {label:10s} k={k:5d} of {S.shape[1]} days: kappa-bar est {kb:.4f} truth {tk:.4f} | "
              f"rho-bar est {(kb-ib)/(1-ib):.3f} truth {(tk-ti)/(1-ti):.3f}", flush=True)
