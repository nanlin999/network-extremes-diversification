"""Return levels of the hazard at each location, from generalized Pareto fits, and their season-block bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize


def _nll(par, y):
    xi, ls = par
    s = np.exp(ls)
    if abs(xi) < 1e-6:
        return y.size * ls + y.sum() / s
    z = 1 + xi * y / s
    return 1e10 if np.any(z <= 0) else y.size * ls + (1 + 1 / xi) * np.log(z).sum()


def gpd_fit(x, run=3, q=0.9):
    """Generalized Pareto fit to the runs-declustered excesses of one daily series.

    The threshold u is the q-quantile of the positive days; clusters of exceedances separated by more than `run`
    days are reduced to their maxima. The exceedance rate is the raw proportion of days above u.
    Returns (u, xi, sigma, rate), or None when there are too few positive days or exceedances.
    """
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


def gpd_quantile(par, p):
    """Level exceeded with daily probability p under the fitted tail."""
    u, xi, s, rate = par
    return float(u + s / xi * ((p / rate) ** (-xi) - 1))


def _levels_one(x, probs, run, q):
    """Fitted level where it lies above the GPD threshold, empirical quantile otherwise."""
    p = gpd_fit(x, run, q)
    if p is None:
        return np.full(len(probs), np.nan)
    return np.array([gpd_quantile(p, pr) if pr < p[3] else np.quantile(x, 1 - pr) for pr in probs])


def return_levels(S, season, r_years=(1.0, 3.0), run=3, q=0.9):
    """r-year return levels x_i(r) of every location (n x len(r_years)); NaN where no fit is possible.

    S is the n x T hazard record and `season` the season label of each day. A day's exceedance probability for an
    r-year level is 1 / (days per season * r).
    """
    S = np.asarray(S, float)
    nseason = np.unique(season).size
    probs = [1 / (S.shape[1] / nseason * r) for r in r_years]
    return np.array([_levels_one(S[i], probs, run, q) for i in range(S.shape[0])])


@dataclass
class BootLevels:
    """Season-block bootstrap draws and the return levels refitted in each draw.

    draws  : B x Y array of resampled season indices (0..Y-1, in the order of np.unique(season))
    levels : B x n x len(r_years) refitted levels
    """
    draws: np.ndarray
    levels: np.ndarray
    r_years: tuple

    def save(self, path):
        np.savez_compressed(path, draws=self.draws, levels=self.levels, r_years=np.array(self.r_years))

    @classmethod
    def load(cls, path, r_years=None):
        """Load saved draws; with r_years, keep only those return periods."""
        z = np.load(path)
        have = [float(v) for v in z["r_years"]]
        if r_years is None:
            return cls(z["draws"], z["levels"], tuple(have))
        cols = [have.index(float(r)) for r in r_years]
        return cls(z["draws"], z["levels"][:, :, cols], tuple(r_years))


def _boot_chunk(args):
    S, days, draws, probs, run, q = args
    out = np.full((len(draws), S.shape[0], len(probs)), np.nan, np.float32)
    for k, d in enumerate(draws):
        idx = np.concatenate([days[y] for y in d])
        for i in range(S.shape[0]):
            out[k, i] = _levels_one(S[i, idx], probs, run, q)
    return out


def bootstrap_levels(S, season, r_years=(1.0, 3.0), B=300, seed=20261218, run=3, q=0.9, n_jobs=1):
    """Resample whole seasons B times and refit every location's return levels in each draw.

    This is the expensive step (B x n generalized Pareto fits) and depends on the hazard record only, so compute it
    once and reuse it for every routine. n_jobs > 1 splits the draws across processes.
    """
    S = np.asarray(S, float)
    seasons, yi = np.unique(season, return_inverse=True)
    Y = seasons.size
    days = [np.flatnonzero(yi == y) for y in range(Y)]
    probs = [1 / (S.shape[1] / Y * r) for r in r_years]
    draws = np.random.default_rng(seed).integers(0, Y, (B, Y))
    if n_jobs <= 1:
        lev = _boot_chunk((S, days, draws, probs, run, q))
    else:
        parts = np.array_split(np.arange(B), n_jobs)
        with ProcessPoolExecutor(n_jobs) as ex:
            lev = np.concatenate(list(ex.map(_boot_chunk, [(S, days, draws[p], probs, run, q) for p in parts])))
    return BootLevels(draws, lev, tuple(r_years))
