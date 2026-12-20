"""Building the routine matrix W (w_ij = share of time residents of location i spend at location j).

Three ways, matching the paper:
  routine_from_shares    : time or visit shares from mobility data (e.g. dwell times of devices by home location)
  routine_from_commuting : home-to-work flows (e.g. LODES jobs) turned into time shares with a work-time model
  routine_at_distance    : hypothetical routines that send the time away from home to places at a set distance
All return a CSR matrix whose rows sum to 1, indexed like `ids` (the rows of the hazard record S).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _index(ids, values):
    pos = pd.Series(np.arange(len(ids)), index=pd.Index(np.asarray(ids)))
    return pos.reindex(np.asarray(values)).to_numpy()


def routine_from_shares(home, dest, share, ids, home_share=None):
    """Routine from a long table of shares: one row per (home location, destination, share).

    share      : time (or visits) that residents of `home` spend at `dest`; rows are normalized to sum to 1, so
                 raw dwell hours or device counts are fine.
    ids        : location identifiers in the order of the rows of S.
    home_share : optional length-n override of w_ii; the off-home shares are then rescaled to 1 - w_ii.
    Locations that appear in no row stay at home (w_ii = 1). Rows whose home or destination is not in `ids` are
    dropped, so the time spent outside the study region is ignored.
    """
    n = len(ids)
    i, j = _index(ids, home), _index(ids, dest)
    v = np.asarray(share, float)
    keep = ~(np.isnan(i) | np.isnan(j)) & (v > 0)
    i, j, v = i[keep].astype(int), j[keep].astype(int), v[keep]
    M = sp.csr_matrix((v, (i, j)), shape=(n, n))
    tot = np.asarray(M.sum(1)).ravel()
    M = sp.diags(np.divide(1, tot, out=np.zeros(n), where=tot > 0)) @ M
    if home_share is not None:
        h = np.asarray(home_share, float)
        off = (M - sp.diags(M.diagonal())).tocsr()
        osum = np.asarray(off.sum(1)).ravel()
        off = sp.diags(np.divide(1 - h, osum, out=np.zeros(n), where=osum > 0)) @ off
        M = off + sp.diags(np.where(osum > 0, h, 1.0))
    M = sp.csr_matrix(M)
    M = M + sp.diags(np.where(np.asarray(M.sum(1)).ravel() > 0, 0.0, 1.0))       # no data: stay at home
    M = sp.csr_matrix(M)
    M.eliminate_zeros()
    return M


def routine_from_commuting(home, work, jobs, ids, pop, work_share=(8 / 24) * (5 / 7)):
    """Routine from home-to-work flows (the LODES construction of the paper).

    Residents of location i spend `work_share` of their time at work if employed (default 8 h a day, 5 days a
    week). With e_i = jobs held by residents of i / population of i (capped at 1) and c_ij = share of those jobs
    located in j:  w_ij = work_share * e_i * c_ij for j != i, and w_ii = 1 - sum_{j != i} w_ij.
    home, work, jobs : one row per (home location, work location, number of jobs), e.g. LODES OD aggregated to
                       tracts (h_geocode[:11], w_geocode[:11], S000).
    """
    n = len(ids)
    pop = np.asarray(pop, float)
    i, j = _index(ids, home), _index(ids, work)
    v = np.asarray(jobs, float)
    keep = ~(np.isnan(i) | np.isnan(j))
    J = sp.csr_matrix((v[keep], (i[keep].astype(int), j[keep].astype(int))), shape=(n, n))
    jobs_res = np.asarray(J.sum(1)).ravel()
    e = np.minimum(np.divide(jobs_res, pop, out=np.zeros(n), where=pop > 0), 1.0)
    C = sp.diags(np.divide(1, jobs_res, out=np.zeros(n), where=jobs_res > 0)) @ J
    off = (C - sp.diags(C.diagonal())).tocsr()
    W = sp.diags(work_share * e) @ off
    W = (W + sp.diags(1 - np.asarray(W.sum(1)).ravel())).tocsr()
    W.eliminate_zeros()
    return W


def routine_at_distance(xy_km, home_share, d, K=20, pop=None, seed=None, ring=(0.8, 1.25), return_dest=False):
    """Hypothetical routine: keep each home share and spread the time away from home equally over K destinations
    whose centroids lie ring[0]*d to ring[1]*d km away, drawn without replacement with probability proportional
    to population. Locations with fewer than K candidates use all of them; locations with none stay at home.
    With K = 1 and return_dest=True, also returns the destination of each location (-1 if none).
    """
    X = np.asarray(xy_km, float)
    n = len(X)
    h = np.asarray(home_share, float)
    pop = np.ones(n) if pop is None else np.asarray(pop, float)
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    dest = np.full(n, -1)
    for i in range(n):
        dist = np.hypot(*(X - X[i]).T)
        cand = np.flatnonzero((dist >= ring[0] * d) & (dist <= ring[1] * d) & (pop > 0))
        if cand.size == 0:
            rows.append(i); cols.append(i); vals.append(1.0)
            continue
        pick = cand if cand.size <= K else rng.choice(cand, K, replace=False, p=pop[cand] / pop[cand].sum())
        rows += [i] * (pick.size + 1); cols += [i] + list(pick)
        vals += [h[i]] + [(1 - h[i]) / pick.size] * pick.size
        if pick.size == 1:
            dest[i] = pick[0]
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return (W, dest) if return_dest else W


def lonlat_to_km(lon, lat, lat0=None):
    """Planar coordinates in km (equirectangular around latitude lat0, default the mean latitude)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    lat0 = np.deg2rad(np.mean(lat) if lat0 is None else lat0)
    return np.c_[lon * 111.32 * np.cos(lat0), lat * 110.57]
