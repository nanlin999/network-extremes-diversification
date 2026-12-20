"""Simulation study for the angular estimator: geometry, routines, field generator, truth, estimators.

Public inputs only: tract centroids and ACS population (smoke-mobility-sim/inputs/tracts.csv,
human-fire acs), and the SYNTHETIC gravity-model routine of the DSS simulation code
(smoke-mobility-sim/synthetic/baseline_od.csv). No Veraset data are used.

Geometry: the n = 1,000 tracts nearest to (-122.25, 38.20) (North Bay / East Bay / Sacramento edge).
Routine: synthetic shares restricted to the region; off-home shares rescaled to keep each home share.

Field (one day t, tracts j):
  event days only (non-event days are 0 everywhere, as most days in the real data):
    S_jt = c_j * ( R_e * q^d * Theta_ej  +  lam^(1/alpha) * L_jt ) + noise_jt
  R_e ~ Pareto(alpha) per event e, d = day within the event (persistence, decay q = 0.7),
  Theta_e = exp(Z_e) / max_j exp(Z_ej), Z_e a Gaussian field with exponential covariance (range lam_km,
  sd sigma); L_jt iid Pareto(alpha) (local extremes, asymptotically independent across tracts);
  c_j tract scale (scenario c: 5 in the eastern half of the region, 1 elsewhere); noise ~ Exp(mean 0.3), light-tailed.
  Events per year ~ Poisson(mu * G_y), G_y ~ Gamma(2, 1/2): some seasons are much smokier.
  Durations ~ Geometric(1/3) on {1, 2, ...}.
Truth (single big jump; MRV with index alpha):
  per event day the common part has tail mass f_c * E[(.)^alpha] with f_c = p / (1 - q^alpha (1 - p)),
  the local part has tail mass lam * c_j^alpha. Hence
    kappa_i     = [f_c E(sum_j w_ij c_j Theta_j)^a + lam sum_j w_ij^a c_j^a] / [f_c c_i^a E Theta_i^a + lam c_i^a]
    kappa_ind_i = sum_j w_ij^a m_j / m_i,   m_j = f_c c_j^a E Theta_j^a + lam c_j^a
    rho_i       = (kappa_i - kappa_ind_i) / (1 - kappa_ind_i)
  The expectations over Theta are bounded integrands, computed by Monte Carlo.
"""
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
SCEN = {   # lam_km: range of the event pattern; sigma: its sd; lam: local-extreme weight; hetero: scale c_j
    # calibrated 14 Dec 2026 (truth with 2e4 draws): rho-bar about 1.00 / 0.14 / 0.91 (8.5% kappa > 1) / 0.61
    "a_regional": dict(lam_km=300.0, sigma=0.3, lam=0.0, hetero=False),
    "b_local":    dict(lam_km=100.0, sigma=0.6, lam=0.3, hetero=False),
    "c_hetero":   dict(lam_km=30.0, sigma=1.0, lam=0.0, hetero=True),
    "d_mixed":    dict(lam_km=100.0, sigma=0.6, lam=0.03, hetero=False),
}
ALPHA, Q_DECAY, P_DUR, MU_EVENTS, T_YEARS = 3.0, 0.7, 1 / 3, 30.0, 15
N_TRACTS, CENTRE = 1000, (-122.25, 38.20)


def geometry(inputs_dir):
    """Region tracts, km coordinates, population, synthetic routine W (CSR, rows sum to 1)."""
    tr = pd.read_csv(inputs_dir / "tracts.csv", dtype={"geoid": str})
    lat0 = np.deg2rad(37.0)
    xy_all = np.c_[tr.lon * 111.32 * np.cos(lat0), tr.lat * 110.57]
    c = np.array([CENTRE[0] * 111.32 * np.cos(lat0), CENTRE[1] * 110.57])
    idx = np.argsort(np.hypot(*(xy_all - c).T))[:N_TRACTS]
    g = tr.geoid.to_numpy()[idx]; xy = xy_all[idx]
    pos = pd.Series(np.arange(N_TRACTS), index=g)
    od = pd.read_csv(inputs_dir / "baseline_od.csv", dtype={"home_geoid": str, "dest_geoid": str})
    od = od[od.home_geoid.isin(pos.index) & od.dest_geoid.isin(pos.index)]
    i = pos[od.home_geoid].to_numpy(); j = pos[od.dest_geoid].to_numpy(); v = od.share.to_numpy()
    home = np.zeros(N_TRACTS); home[i[i == j]] = v[i == j]
    off = sp.csr_matrix((np.where(i != j, v, 0.0), (i, j)), shape=(N_TRACTS, N_TRACTS))
    offsum = np.asarray(off.sum(1)).ravel()
    scale = np.divide(1 - home, offsum, out=np.zeros(N_TRACTS), where=offsum > 0)
    home = np.where(offsum > 0, home, 1.0)
    W = (sp.diags(scale) @ off + sp.diags(home)).tocsr()
    W.eliminate_zeros()
    return g, xy, W


def chol_field(xy, lam_km, sigma):
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    C = sigma ** 2 * np.exp(-D / lam_km) + 1e-8 * np.eye(len(xy))
    return np.linalg.cholesky(C)


def theta_draws(L, m, rng):
    Z = rng.standard_normal((m, L.shape[0])) @ L.T
    Y = np.exp(Z - Z.max(1, keepdims=True))                 # = exp(Z) / max exp(Z), in (0, 1]
    return Y


def scales(xy, hetero):
    if not hetero:
        return np.ones(len(xy))
    return np.where(xy[:, 0] > np.quantile(xy[:, 0], 0.5), 5.0, 1.0)   # eastern half: 5 times the scale


def truth(xy, W, sc, rng, m=200_000, chunk=5000):
    a, p = ALPHA, P_DUR
    f_c = p / (1 - Q_DECAY ** a * (1 - p))
    L = chol_field(xy, sc["lam_km"], sc["sigma"]); c = scales(xy, sc["hetero"])
    num = np.zeros(len(xy)); eth = np.zeros(len(xy))
    for _ in range(m // chunk):
        Th = theta_draws(L, chunk, rng)
        num += ((W @ (Th * c).T) ** a).sum(1)
        eth += (Th ** a).sum(0)
    num /= m; eth /= m
    Wa = W.copy(); Wa.data = Wa.data ** a
    mj = f_c * c ** a * eth + sc["lam"] * c ** a
    kappa = (f_c * num + sc["lam"] * (Wa @ c ** a)) / mj
    kind = (Wa @ mj) / mj
    return {"kappa": kappa, "kappa_ind": kind, "rho": (kappa - kind) / (1 - kind), "f_c": f_c, "c": c}


def simulate(xy, sc, rng, L=None):
    """Return S (n x T) and year index per day."""
    n = len(xy); days_per = 365; T = T_YEARS * days_per
    year = np.repeat(np.arange(T_YEARS), days_per)
    L = chol_field(xy, sc["lam_km"], sc["sigma"]) if L is None else L
    c = scales(xy, sc["hetero"])
    S = np.zeros((n, T)); event_day = np.zeros(T, bool)
    G = rng.gamma(2.0, 0.5, T_YEARS)
    for y in range(T_YEARS):
        for _ in range(rng.poisson(MU_EVENTS * G[y])):
            start = y * days_per + rng.integers(days_per)
            D = rng.geometric(P_DUR)
            R = rng.random() ** (-1 / ALPHA)
            th = theta_draws(L, 1, rng)[0]
            for d in range(D):
                t = start + d
                if t >= T:
                    break
                S[:, t] += c * R * Q_DECAY ** d * th
                event_day[t] = True
    ed = np.flatnonzero(event_day)
    if sc["lam"] > 0:
        S[:, ed] += c[:, None] * sc["lam"] ** (1 / ALPHA) * rng.random((n, ed.size)) ** (-1 / ALPHA)
    S[:, ed] += rng.exponential(0.3, (n, ed.size))
    return S, year


# ---------- naive per-tract GPD (fits E_i and S_i separately) -------------------------------------
def _nll(par, y):
    xi, ls = par; s = np.exp(ls)
    if abs(xi) < 1e-6:
        return y.size * ls + y.sum() / s
    z = 1 + xi * y / s
    return 1e10 if np.any(z <= 0) else y.size * ls + (1 + 1 / xi) * np.log(z).sum()


def gpd_fit(x, run=3, q=0.9):
    """GPD for runs-declustered excesses above the q-quantile of positive days; the exceedance rate is the
    raw proportion of days above the threshold. Returns (u, xi, sigma, rate) or None."""
    pos = x[x > 0]
    if pos.size < 30:
        return None
    u = np.quantile(pos, q)
    exc = np.flatnonzero(x > u)
    if exc.size < 10:
        return None
    groups = np.split(exc, np.flatnonzero(np.diff(exc) > run) + 1)
    y = np.array([x[g].max() for g in groups]) - u
    if y.size < 5:
        return None
    r = minimize(_nll, [0.2, np.log(y.mean())], args=(y,), method="Nelder-Mead")
    return u, r.x[0], np.exp(r.x[1]), exc.size / x.size


def gpd_tail_prob(par, level):
    u, xi, s, rate = par
    z = 1 + xi * (level - u) / s
    return float(rate * z ** (-1 / xi)) if z > 0 else 0.0


def gpd_quantile(par, p):
    u, xi, s, rate = par
    return float(u + s / xi * ((p / rate) ** (-xi) - 1))
