"""Angular (spectral) estimator for tail functionals of network-weighted aggregates of one field.

For a routine w (weights on tracts J, home tract at position h in J) and a day-by-tract array S_J (|J| x T):

  radius   r_t = max(S_ht, w' S_Jt)       ("target" radius: a norm on R_+^J because w > 0 on J), or
           r_t = max_j S_jt                ("max" radius)
  angles   theta_t = S_Jt / r_t on the k days with the largest r_t
  Under MRV with index alpha, with Phi the angular measure for this norm,
    kappa      = int (w'theta)^a dPhi / int theta_h^a dPhi           (Proposition 1)
    kappa_ind  = int sum_j w_j^a theta_j^a dPhi / int theta_h^a dPhi  (asymptotic-independence part; P2)
    sync share = 1 - kappa_ind / kappa      (share of the aggregate's tail mass due to coinciding extremes)
    rho        = (kappa - kappa_ind) / (1 - kappa_ind)
                 (synchronisation index: 0 = asymptotic independence, 1 = complete dependence, equal tails)
    kappa_red  = int (w_h theta_h + (1 - w_h) min_{j in M} theta_j)^a dPhi / int theta_h^a dPhi
                 (P4 bound: off-home time redirected to the least smoky of the routine's M main destinations)
    kappa_evac = int (min(theta_h, min_{j in M} theta_j))^a dPhi / int theta_h^a dPhi
                 (P4 bound: all time, home included, in the least smoky of home and the M main destinations)
  M = the n_avoid off-home destinations with the largest weights (default 5).
  Each is a ratio of sums over the top-k angles. The normalising constants cancel, so no estimate of the
  radial tail is needed for these ratios. Return levels (uses alpha and the k-th largest radius r_(k)):
    q_Y(p) ~ r_(k) * (k / (T p))^(1/a) * (mean_topk g_Y(theta)^a)^(1/a),
  with g_Y(theta) = theta_h for home smoke and w'theta for exposure.

The functions keep, per routine, the top-K candidate days (K > k) with their per-day terms, so that a
year-block bootstrap can re-select the top k days within each resample without touching the raw field.
"""
import numpy as np

TERMS = ("lin", "home", "red", "evac")          # base angle functionals; powered by alpha later


def routine_terms(SJ, w, h, K, radius="target", n_avoid=5):
    """Return dict with the top-K days of the radius: 'day', 'r' and base functionals of theta.

    SJ : |J| x T array (float), w : weights on J (sum 1, all > 0), h : index of the home tract in J.
    'ind_<a>' terms need alpha, so the angles themselves are returned for the caller ('theta').
    """
    E = w @ SJ
    r = np.maximum(SJ[h], E) if radius == "target" else SJ.max(0)
    K = min(K, int((r > 0).sum()))
    day = np.argpartition(-r, K - 1)[:K]
    day = day[np.argsort(-r[day])]
    th = SJ[:, day] / r[day]
    others = np.delete(np.arange(w.size), h)
    main = others[np.argsort(-w[others])[:n_avoid]]
    offmin = th[main].min(0) if main.size else th[h]
    return {"day": day, "r": r[day], "lin": w @ th, "home": th[h],
            "red": w[h] * th[h] + (1 - w[h]) * offmin,
            "evac": np.minimum(th[h], offmin), "theta": th}


def ind_term(theta, w, alpha):
    """sum_j w_j^alpha theta_j^alpha for each day (asymptotic-independence functional)."""
    return (w[:, None] ** alpha * theta ** alpha).sum(0)


def estimates(tt, alpha, k, weights=None):
    """Ratio estimates from the top-k days (weights = bootstrap multiplicities, sorted like tt['r'])."""
    K = tt["r"].size
    if weights is None:
        weights = np.ones(K)
    cs = np.cumsum(weights)
    we = np.clip(k - (cs - weights), 0, weights)             # fractional weight for the k-th day
    den = we @ tt["home"] ** alpha
    out = {}
    for nm in ("lin", "red", "evac"):
        out[nm] = (we @ tt[nm] ** alpha) / den if den > 0 else np.nan
    out["ind"] = (we @ tt[f"ind_{alpha}"]) / den if den > 0 else np.nan
    out["k_eff"] = float(we.sum())
    return out


def return_level_ratio(tt, alpha, k):
    """q_E(p) / q_S(p) from the angular estimate (independent of p above the threshold)."""
    g_e = np.mean(tt["lin"][:k] ** alpha); g_s = np.mean(tt["home"][:k] ** alpha)
    return (g_e / g_s) ** (1 / alpha) if g_s > 0 else np.nan


def return_level(tt, alpha, k, T, p, which="home"):
    """Model-based level exceeded with daily probability p (needs r_(k) and alpha)."""
    g = np.mean(tt[which][:k] ** alpha)
    return tt["r"][k - 1] * (k / (T * p)) ** (1 / alpha) * g ** (1 / alpha)
