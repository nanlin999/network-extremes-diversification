"""Tail diversification, potential relief and synchronization of exposure under a routine W.

Notation (Section 2 of the paper):
    S        n x T hazard record (locations x days)
    W        n x n routine matrix, w_ij = share of time residents of i spend at j (rows sum to 1)
    E = W S  exposure;  E_dec = w_ii S_i + sum_{j != i} w_ij S'_j with S' an independent copy of the field
    kappa_i(x)     = P(E_i > x) / P(S_i > x)           at the location's own r-year level x = x_i(r)
    kappa_dec_i(x) = P(E_dec_i > x) / P(S_i > x)
    1 - kappa = (1 - kappa_dec) (1 - rho):  realized relief = potential relief x (1 - synchronization)

Estimation (Section 3): counting exceedances of each location's GPD-fitted return level; the independent copy is
approximated by shifting the destinations' record by whole seasons (circularly) and averaging over shifts;
population means weight locations by population; intervals come from a season-block bootstrap with the return
levels refitted in every draw, widened by the small-sample factor f = t_{Y-1,.975} sqrt(Y/(Y-1)) / 1.96.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import t as tdist

from .levels import BootLevels, bootstrap_levels, return_levels

QUANTITIES = ("kappa_bar", "kappa_dec_bar", "realized_relief", "potential_relief", "relief_lost", "rho_bar",
              "chi_bar", "rho_minus_chi")


@dataclass
class TailResult:
    """Output of tail_diversification.

    summary  : DataFrame, one row per return period: population means and their 95% intervals (columns *_lo, *_hi)
    location : per-location arrays: levels (n x R), kappa and kappa_dec (n x R, counted), travels (bool)
    draws    : bootstrap draws of the population quantities, B x R x len(QUANTITIES)
    settings : the settings used
    """
    summary: pd.DataFrame
    location: dict
    draws: np.ndarray
    settings: dict = field(default_factory=dict)


def small_sample_factor(Y):
    """Widening factor for percentile intervals from a bootstrap over Y blocks (1.133 for Y = 15)."""
    return float(tdist.ppf(0.975, Y - 1) * np.sqrt(Y / (Y - 1)) / 1.96)


def check_routine(W, n=None, tol=1e-6):
    """Return W as CSR after checking that it is square, non-negative and has rows summing to 1."""
    W = sp.csr_matrix(W, dtype=float)
    if W.shape[0] != W.shape[1] or (n is not None and W.shape[0] != n):
        raise ValueError(f"W must be n x n with n = number of locations in S; got {W.shape}")
    if W.data.size and W.data.min() < 0:
        raise ValueError("W has negative entries")
    rs = np.asarray(W.sum(1)).ravel()
    if np.abs(rs - 1).max() > tol:
        raise ValueError(f"rows of W must sum to 1 (max deviation {np.abs(rs - 1).max():.2e})")
    return W


def default_shifts(Y):
    """Season shifts for the decoupled benchmark: four shifts spread over the record (3, 6, 9, 12 for Y = 15)."""
    s = sorted({int(round(Y * k / 5)) for k in range(1, 5)} - {0, Y})
    if not s:
        raise ValueError("need at least 2 seasons for the decoupled benchmark")
    return tuple(s)


def tail_diversification(S, W, season, pop=None, r_years=(1.0, 3.0), levels=None, refit=True, boot=None, B=300,
                         shifts=None, chi_dest=None, seed=20261217, n_jobs=1, within_season_days=None):
    """Potential relief, realized relief and synchronization of exposure E = W S at each location's r-year levels.

    Parameters
    ----------
    S        : array n x T, daily hazard at n locations (e.g. smoke PM2.5 by census tract); T days in Y seasons.
               Seasons should have the same number of days (full years, or a fixed fire-season window), because
               the decoupled benchmark shifts the record by whole seasons.
    W        : n x n routine matrix (dense or scipy.sparse), rows summing to 1; see tailsync.routines.
    season   : length-T labels of the season (e.g. year) of each day; seasons are the bootstrap blocks.
    pop      : length-n population weights for the population means (default: equal weights).
    r_years  : return periods in seasons.
    levels   : n x len(r_years) return levels; computed with tailsync.return_levels if omitted.
    refit    : if True, intervals use return levels refitted in every bootstrap draw (recommended; see the
               simulation study). If False, levels are held fixed in the bootstrap (faster, intervals too narrow
               when neighboring locations share their record).
    boot     : BootLevels from tailsync.bootstrap_levels (reuse it across routines: it depends on S only).
               Computed here if refit=True and boot is None (B x n GPD fits: slow for thousands of locations).
    B        : number of bootstrap draws when boot is computed here or refit=False.
    shifts   : season shifts for the decoupled benchmark (default: tailsync.core.default_shifts(Y)).
    within_season_days : optional shifts in days (e.g. (-28, -14, 14, 28)) applied circularly within each season
               instead of the season shifts. This benchmark keeps the season, so it removes only the co-occurrence
               of extremes on the same days, not the tendency of an active season to be active everywhere.
    chi_dest : optional length-n array of one destination per location (-1 for none); then the pairwise tail
               dependence chi_i = P(S_dest > x_dest | S_i > x_i) is also counted, as for the synchronization curve.
    seed     : seed of the fixed-level bootstrap draws (refit=False).
    n_jobs   : processes for bootstrap_levels when it is computed here.

    Returns
    -------
    TailResult
    """
    S = np.asarray(S, dtype=float)
    n, T = S.shape
    seasons, yi = np.unique(np.asarray(season), return_inverse=True)
    Y = seasons.size
    if len(season) != T:
        raise ValueError("season must have one label per day (column of S)")
    lens = np.bincount(yi)
    if lens.max() - lens.min() > 0.02 * lens.mean():   # leap days are fine
        warnings.warn("seasons differ in length; the decoupled benchmark shifts by the mean season length")
    DPY = T / Y
    r_years = tuple(float(r) for r in r_years)
    R = len(r_years)
    W = check_routine(W, n)
    pop = np.ones(n) if pop is None else np.asarray(pop, float)
    shifts = default_shifts(Y) if shifts is None else tuple(shifts)
    if within_season_days is None:
        perms = [np.roll(np.arange(T), -int(round(DPY * s))) for s in shifts]
    else:
        perms = []
        for s in within_season_days:
            perm = np.arange(T)
            for y in range(Y):
                idx = np.flatnonzero(yi == y)
                perm[idx] = np.roll(idx, -int(s))
            perms.append(perm)
    if levels is None:
        levels = return_levels(S, season, r_years)
    levels = np.asarray(levels, float).reshape(n, R)

    wii = W.diagonal()
    Woff = (W - sp.diags(wii)).tocsr()
    Woff.eliminate_zeros()
    travels = np.diff(Woff.indptr) > 0
    onehot = sp.csr_matrix((np.ones(T), (np.arange(T), yi)), shape=(T, Y))
    dest = None if chi_dest is None else np.asarray(chi_dest, int)

    def counts(X, lv):                      # n x Y counts of X_it > x_i by season
        return np.asarray((X > lv[:, None]).astype(np.float32) @ onehot)

    # ---- refit bootstrap: draws and the lowest level any draw uses (sparse candidate days) --------------------
    if refit:
        if boot is None:
            boot = bootstrap_levels(S, season, r_years, B=B, n_jobs=n_jobs)
        if tuple(float(r) for r in boot.r_years) != r_years:
            raise ValueError("boot.r_years must equal r_years (use BootLevels.load(path, r_years))")
        if boot.levels.shape[1] != n or boot.draws.shape[1] != Y:
            raise ValueError("boot was computed for a different record")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # locations with no fit in any draw
            thr = np.fmin(np.nanmin(boot.levels, axis=(0, 2)), np.nanmin(levels, 1))
        thr = np.where(np.isfinite(thr), thr, np.inf)
        draws = boot.draws
    else:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, Y, (B, Y))

    def candidates(X, with_dest=False):
        r, c = np.nonzero(X > thr[:, None])
        out = [r, X[r, c], yi[c]]
        if with_dest:
            ok = dest[r] >= 0
            out.append(np.where(ok, S[np.maximum(dest[r], 0), c], -np.inf))
        return out

    # ---- counts at the point-estimate levels, and candidates for the refit draws ----------------------------
    cS = [counts(S, levels[:, m]) for m in range(R)]
    E = W @ S
    cE = [counts(E, levels[:, m]) for m in range(R)]
    candE = candidates(E) if refit else None
    del E
    cD = [np.zeros((n, Y)) for _ in range(R)]
    candD = []
    for perm in perms:
        D = wii[:, None] * S + Woff @ S[:, perm]
        for m in range(R):
            cD[m] += counts(D, levels[:, m]) / len(perms)
        if refit:
            candD.append(candidates(D))
        del D
    cJ = None
    if dest is not None:
        cJ = []
        has = dest >= 0
        for m in range(R):
            lv = levels[:, m]
            M = (S > lv[:, None]) & np.where(has[:, None], S[np.maximum(dest, 0)] > lv[np.maximum(dest, 0)][:, None], False)
            cJ.append(np.asarray(M.astype(np.float32) @ onehot))
    candS = candidates(S, with_dest=dest is not None) if refit else None

    def popmeans(k, d, c):
        ok = travels & np.isfinite(k) & np.isfinite(d) & (pop > 0)
        if not ok.any():
            return np.full(len(QUANTITIES), np.nan)
        pw = pop[ok] / pop[ok].sum()
        kb, db = pw @ k[ok], pw @ d[ok]
        rho = (kb - db) / (1 - db)
        cb = np.nan
        if c is not None:
            ok2 = ok & np.isfinite(c)
            cb = (pop[ok2] @ c[ok2]) / pop[ok2].sum() if ok2.any() else np.nan
        return np.array([kb, db, 1 - kb, 1 - db, kb - db, rho, cb, rho - cb])

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

    def fixed_level(mult, m):
        nS = cS[m] @ mult
        c = ratio(cJ[m] @ mult, nS) if cJ is not None else None
        return ratio(cE[m] @ mult, nS), ratio(cD[m] @ mult, nS), c

    one = np.ones(Y)
    est = np.array([popmeans(*fixed_level(one, m)) for m in range(R)])           # R x Q
    k_loc = np.column_stack([fixed_level(one, m)[0] for m in range(R)])
    d_loc = np.column_stack([fixed_level(one, m)[1] for m in range(R)])

    def refit_count(cand, mult, lv, joint=False):
        r, v, y = cand[:3]
        hit = v > lv[r]
        if joint:
            hit &= cand[3] > lv[np.maximum(dest[r], 0)]
        return np.bincount(r, weights=hit * mult[y], minlength=n)

    out = np.full((len(draws), R, len(QUANTITIES)), np.nan)
    for b, dr in enumerate(draws):
        mult = np.bincount(dr, minlength=Y).astype(float)
        for m in range(R):
            if not refit:
                out[b, m] = popmeans(*fixed_level(mult, m))
                continue
            lv = boot.levels[b, :, m]
            lv = np.where(np.isfinite(lv), lv, np.inf)
            nS = refit_count(candS, mult, lv)
            nE = refit_count(candE, mult, lv)
            nD = np.mean([refit_count(c, mult, lv) for c in candD], 0)
            c = ratio(refit_count(candS, mult, lv, joint=True), nS) if dest is not None else None
            out[b, m] = popmeans(ratio(nE, nS), ratio(nD, nS), c)

    F = small_sample_factor(Y)
    rows = []
    for m, r in enumerate(r_years):
        row = {"r_years": r, "median_level": float(np.nanmedian(levels[:, m])),
               "n_used": int((travels & np.isfinite(k_loc[:, m]) & np.isfinite(d_loc[:, m]) & (pop > 0)).sum())}
        for q, name in enumerate(QUANTITIES):
            e = est[m, q]
            row[name] = e
            v = out[:, m, q]
            if np.isfinite(e) and np.isfinite(v).sum() > 1:
                lo, hi = np.nanquantile(v, [0.025, 0.975])
                row[name + "_lo"], row[name + "_hi"] = e - F * (e - lo), e + F * (hi - e)
            else:
                row[name + "_lo"] = row[name + "_hi"] = np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    if dest is None:
        summary = summary.drop(columns=[c for c in summary if c.startswith(("chi_bar", "rho_minus_chi"))])
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_loc = (k_loc - d_loc) / (1 - d_loc)
    location = {"levels": levels, "kappa": k_loc, "kappa_dec": d_loc, "rho": rho_loc, "travels": travels}
    settings = {"n": n, "T": T, "Y": Y, "shifts": shifts, "within_season_days": within_season_days,
                "refit": refit, "B": len(draws),
                "interval_factor": F, "r_years": r_years}
    return TailResult(summary, location, out, settings)


def synchronization_curve(S, season, xy_km, home_share, distances, pop=None, r_years=(1.0,), levels=None,
                          refit=True, boot=None, B=300, ring=(0.8, 1.25), seed=20261219, n_jobs=1):
    """Synchronization curve rho-bar(x; d) and extremogram chi-bar(x; d) (Section 2.4).

    For each distance d, every location keeps its home share and spends the rest of its time at one destination
    whose centroid lies between ring[0]*d and ring[1]*d km away, drawn with probability proportional to
    population (seed + int(d)). Returns a DataFrame with one row per distance and return period.
    """
    from .routines import routine_at_distance
    S = np.asarray(S, float)
    r_years = tuple(float(r) for r in r_years)
    if levels is None:
        levels = return_levels(S, season, r_years)
    if refit and boot is None:
        boot = bootstrap_levels(S, season, r_years, B=B, n_jobs=n_jobs)
    frames = []
    for d in distances:
        W, dest = routine_at_distance(xy_km, home_share, d, K=1, pop=pop, seed=seed + int(d), ring=ring,
                                      return_dest=True)
        res = tail_diversification(S, W, season, pop=pop, r_years=r_years, levels=levels, refit=refit, boot=boot,
                                   B=B, chi_dest=dest)
        frames.append(res.summary.assign(distance_km=d))
    df = pd.concat(frames, ignore_index=True)
    return df[["distance_km"] + [c for c in df.columns if c != "distance_km"]]
