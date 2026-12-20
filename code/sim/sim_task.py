"""One simulation replicate: simulate a 15-year field, apply every estimator, save per-tract estimates.

Usage (from the project root): python code/sim/sim_task.py SCENARIO REP
Writes sim_out/<scenario>/rep_<REP>.npz and skips if it exists (restartable).
Seed = 20261216 + 1000 * scenario index + REP.

Estimand (decided 15 Dec 2026): finite-level kappa_i(x) and rho_i(x) at the tract's r-year return level of S_i
(r = 1 and 10; also 0.3 for counting), with rho from the decoupled benchmark (code/sim/truth_level.py):
    kappa_dec_i(x) = P(w_ii S_i + sum_{j!=i} w_ij S'_j > x) / P(S_i > x),  S' an independent copy.
In the data the independent copy is the same record with destinations shifted by s whole years,
s in SHIFTS (cyclic over the 15 seasons), averaged over shifts.

Estimators, all with alpha = 3 (true value; alpha is not the object of this study):
  angK    / angdecK  : angular estimator (target radius max(S_i, E_i)), top K days, K = 25, 50, 100; the
                       decoupled version uses the shifted records (4 x 15 pseudo-years, top 4K days). Under the
                       angular model kappa(x) is flat above the threshold, so the same value serves every level.
  indK               : asymptotic-independence part (limit-theory rho, kept for comparison with the limit)
  max50              : angular estimator with the max radius, k = 50
  cnt<r> / cntdec<r> : counted at the empirical r-year level of S_i (r = 0.3, 1): #(E_i > x) / #(S_i > x)
  lvl1   / lvldec1   : level-matched angular estimator (added 17 Dec 2026): the days whose target radius
                       max(S_i, E_i) exceeds the empirical 1-year level x of S_i (k varies by tract), so that
                       the angles describe the tail at the target level rather than at the 25th-largest day
  cntg1  / cntgdec1  : counted at the GPD-fitted 1-year level of S_i (added 17 Dec 2026). The empirical order
                       statistic as threshold biases cnt1 upwards (+0.03 in a_regional) because the threshold sits
                       on a data point; a smooth level removes this (local check: |bias| <= 0.004 in all scenarios)
  gpd<r> / gpddec<r> : separate GPD fits to S_i, E_i (and the pooled shifted Edec_i); kappa at the S-fitted
                       r-year level (r = 1, 10)
Bootstrap: 15 season blocks, B = 200, percentile 95% intervals for kappa-bar and rho-bar from ang25 / angdec25,
lvl1 / lvldec1, cnt1 / cntdec1 and cntg1 / cntgdec1. The level x is held at its full-sample value within the bootstrap.
"""
import sys, time, platform
from pathlib import Path
import numpy as np, scipy
import scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim_lib as L
import angular as A

SHIFTS = (3, 6, 9, 12)
scen, rep = sys.argv[1], int(sys.argv[2])
root = Path.cwd()
out = root / "sim_out" / scen / f"rep_{rep:04d}.npz"
if out.exists():
    print("exists", out); sys.exit(0)
out.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
k_sc = list(L.SCEN).index(scen)
rng = np.random.default_rng(20261216 + 1000 * k_sc + rep)
g, xy, W = L.geometry(root / "inputs")
n = len(g); a = L.ALPHA
S, year = L.simulate(xy, L.SCEN[scen], rng)
T = S.shape[1]; uy = np.unique(year); NY = uy.size; DPY = T // NY
E = W @ S
wii = W.diagonal(); Woff = (W - sp.diags(wii)).tocsr()
Edec = [wii[:, None] * S + Woff @ np.roll(S, -DPY * s, axis=1) for s in SHIFTS]
KC, B, NS = 300, 200, len(SHIFTS)

names = [f"{p}{k}" for k in (25, 50, 100) for p in ("ang", "angdec", "ind")] + ["max50", "maxind50"] + \
        [f"{p}{r}" for r in ("03", "1") for p in ("cnt", "cntdec")] + \
        [f"{p}{r}" for r in ("1", "10") for p in ("gpd", "gpddec")] + ["lvl1", "lvldec1", "cntg1", "cntgdec1"]
res = {nm: np.full(n, np.nan) for nm in names}
st = {nm: np.full((n, KC), np.nan) for nm in ("lin", "home", "r")}
sd = {nm: np.full((n, NS * KC), np.nan) for nm in ("lin", "home", "r")}
x1 = np.full(n, np.nan)                                 # empirical 1-year level of S_i
cy = {nm: np.zeros((n, NY)) for nm in ("S", "E", "D")}
cg = {nm: np.zeros((n, NY)) for nm in ("S", "E", "D")}  # same at the GPD-fitted 1-year level  # per-season exceedance counts of x1 (D: mean over shifts)
yr = np.zeros((n, KC), int); yd = np.zeros((n, NS * KC), int)
for i in range(n):
    a_, b_ = W.indptr[i], W.indptr[i + 1]
    J, w = W.indices[a_:b_], W.data[a_:b_]
    if J.size < 2:
        continue                                        # stays at home: kappa = 1 trivially
    h = int(np.flatnonzero(J == i)[0]); SJ = S[J]
    # angular, joint record
    tt = A.routine_terms(SJ, w, h, KC); tt[f"ind_{a}"] = A.ind_term(tt["theta"], w, a)
    for k in (25, 50, 100):
        e = A.estimates(tt, a, k); res[f"ang{k}"][i] = e["lin"]; res[f"ind{k}"][i] = e["ind"]
    m = tt["r"].size
    st["lin"][i, :m] = tt["lin"]; st["home"][i, :m] = tt["home"]; st["r"][i, :m] = tt["r"]; yr[i, :m] = year[tt["day"]]
    # angular, decoupled record (destinations shifted by whole years, shifts stacked as pseudo-days)
    SD = np.concatenate([np.vstack([np.roll(SJ, -DPY * s, axis=1)[:h], SJ[h:h + 1], np.roll(SJ, -DPY * s, axis=1)[h + 1:]])
                         for s in SHIFTS], axis=1)
    td = A.routine_terms(SD, w, h, NS * KC); td[f"ind_{a}"] = A.ind_term(td["theta"], w, a)
    for k in (25, 50, 100):
        res[f"angdec{k}"][i] = A.estimates(td, a, NS * k)["lin"]
    m = td["r"].size
    sd["lin"][i, :m] = td["lin"]; sd["home"][i, :m] = td["home"]; sd["r"][i, :m] = td["r"]; yd[i, :m] = year[td["day"] % T]
    # max radius
    tm = A.routine_terms(SJ, w, h, 60, radius="max"); tm[f"ind_{a}"] = A.ind_term(tm["theta"], w, a)
    e = A.estimates(tm, a, 50); res["max50"][i] = e["lin"]; res["maxind50"][i] = e["ind"]
    # counting at the empirical r-year level of S_i
    srt = np.sort(S[i])[::-1]
    for r, nm in ((0.3, "03"), (1.0, "1")):
        nexc = int(round(NY / r)); x = srt[nexc]
        res[f"cnt{nm}"][i] = (E[i] > x).sum() / nexc
        res[f"cntdec{nm}"][i] = np.mean([(D[i] > x).sum() for D in Edec]) / nexc
        if nm == "1":
            x1[i] = x
            cy["S"][i] = np.bincount(year[S[i] > x], minlength=NY); cy["E"][i] = np.bincount(year[E[i] > x], minlength=NY)
            cy["D"][i] = np.mean([np.bincount(year[D[i] > x], minlength=NY) for D in Edec], 0)
    # level-matched angular: all stored days with target radius above x1 (K is ample: about 15-25 such days)
    k1 = int((tt["r"] > x1[i]).sum()); kd1 = int((td["r"] > x1[i]).sum())
    if k1 > 0 and kd1 > 0:
        res["lvl1"][i] = A.estimates(tt, a, k1)["lin"]; res["lvldec1"][i] = A.estimates(td, a, kd1)["lin"]
    # naive GPD fits
    ps, pe = L.gpd_fit(S[i]), L.gpd_fit(E[i])
    pd_ = L.gpd_fit(np.concatenate([D[i] for D in Edec]))
    if ps is not None:
        xg = L.gpd_quantile(ps, 1 / DPY); nsg = (S[i] > xg).sum() if np.isfinite(xg) else 0
        if nsg > 0:
            res["cntg1"][i] = (E[i] > xg).sum() / nsg
            res["cntgdec1"][i] = np.mean([(D[i] > xg).sum() for D in Edec]) / nsg
            cg["S"][i] = np.bincount(year[S[i] > xg], minlength=NY); cg["E"][i] = np.bincount(year[E[i] > xg], minlength=NY)
            cg["D"][i] = np.mean([np.bincount(year[D[i] > xg], minlength=NY) for D in Edec], 0)
        for r in (1, 10):
            p = 1 / (DPY * r); x = L.gpd_quantile(ps, p)
            if np.isfinite(x):
                if pe is not None:
                    res[f"gpd{r}"][i] = L.gpd_tail_prob(pe, x) / p
                if pd_ is not None:
                    res[f"gpddec{r}"][i] = L.gpd_tail_prob(pd_, x) / p
t_est = time.time() - t0


def wsum(store, years, mult, k):
    wt = mult[years].astype(float); wt[np.isnan(store["home"])] = 0
    cs = np.cumsum(wt, 1); we = np.clip(k - (cs - wt), 0, wt)
    den = (we * np.nan_to_num(store["home"]) ** a).sum(1)
    return (we * np.nan_to_num(store["lin"]) ** a).sum(1) / np.where(den > 0, den, np.nan)


def wthr(store, years, mult, u):
    wt = mult[years].astype(float) * (np.nan_to_num(store["r"]) > u[:, None])
    den = (wt * np.nan_to_num(store["home"]) ** a).sum(1)
    return (wt * np.nan_to_num(store["lin"]) ** a).sum(1) / np.where(den > 0, den, np.nan)


def wcnt(mult, c=cy):
    nS = c["S"] @ mult
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c["E"] @ mult) / np.where(nS > 0, nS, np.nan), (c["D"] @ mult) / np.where(nS > 0, nS, np.nan)


def pop(kap, dec):
    ok = np.isfinite(kap) & np.isfinite(dec)
    kb, db = kap[ok].mean(), dec[ok].mean()
    return kb, (kb - db) / (1 - db)


def pop_boot(mult):
    return (*pop(wsum(st, yr, mult, 25), wsum(sd, yd, mult, NS * 25)),
            *pop(wthr(st, yr, mult, x1), wthr(sd, yd, mult, x1)), *pop(*wcnt(mult)), *pop(*wcnt(mult, cg)))


summ = {}
for est, dec in [(f"ang{k}", f"angdec{k}") for k in (25, 50, 100)] + [("cnt03", "cntdec03"), ("cnt1", "cntdec1"),
                                                                     ("gpd1", "gpddec1"), ("gpd10", "gpddec10"),
                                                                     ("lvl1", "lvldec1"), ("cntg1", "cntgdec1")]:
    summ[f"bar_{est}"] = np.array(pop(res[est], res[dec]))                       # (kappa-bar, rho-bar)
for k in (25, 50, 100):
    summ[f"bar_lim{k}"] = np.array(pop(res[f"ang{k}"], res[f"ind{k}"]))            # limit-theory rho
boots = np.array([pop_boot(np.bincount(rng.integers(0, NY, NY), minlength=NY)) for _ in range(B)])
np.savez_compressed(out, **{k: v.astype(np.float32) for k, v in res.items()}, **summ,
                    ci_kappa=np.quantile(boots[:, 0], [.025, .975]), ci_rho=np.quantile(boots[:, 1], [.025, .975]),
                    ci_kappa_lvl1=np.nanquantile(boots[:, 2], [.025, .975]), ci_rho_lvl1=np.nanquantile(boots[:, 3], [.025, .975]),
                    ci_kappa_cnt1=np.nanquantile(boots[:, 4], [.025, .975]), ci_rho_cnt1=np.nanquantile(boots[:, 5], [.025, .975]),
                    ci_kappa_cntg1=np.nanquantile(boots[:, 6], [.025, .975]), ci_rho_cntg1=np.nanquantile(boots[:, 7], [.025, .975]),
                    n_event_days=int((S.max(0) > 0).sum()), seconds=time.time() - t0, seconds_est=t_est,
                    host=platform.node(), versions=f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
kb, rb = summ["bar_ang25"]
print(f"{scen} rep {rep}: ang25 kappa_bar {kb:.4f} rho_bar {rb:.4f} | cnt1 {summ['bar_cnt1'].round(4)} | "
      f"lvl1 {summ['bar_lvl1'].round(4)} | cntg1 {summ['bar_cntg1'].round(4)} | gpd10 {summ['bar_gpd10'].round(4)} | seconds {time.time()-t0:.1f}")
