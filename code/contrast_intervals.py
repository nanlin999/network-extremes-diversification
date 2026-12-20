"""Intervals for the contrasts behind the decomposition (added 18 Dec 2026).

Usage (from the project root): python code/contrast_intervals.py
  1. Simulation check: coverage of the intervals in sim_out/<scenario>/boot_*.npz -> sim_out/contrast_report.md
  2. California: adds "contrasts" to out/level_lodes_2019.json and restricted/level_veraset_week.json

Contrasts, for population means at a return level:
  potential relief  P = 1 - kappa_dec-bar
  realized relief   1 - kappa-bar
  lost relief       L = kappa-bar - kappa_dec-bar = P - (1 - kappa-bar) = P * rho-bar
kappa_dec-bar is recovered exactly from the saved draws of (kappa-bar, rho-bar), since
rho-bar = (kappa-bar - kappa_dec-bar) / (1 - kappa_dec-bar)  =>  kappa_dec-bar = (kappa-bar - rho-bar) / (1 - rho-bar).
Interval: as for kappa-bar and rho-bar (code/final_intervals.py): percentile interval of the refitted-level draws,
widened around the estimate by f = t_{Y-1,.975} sqrt(Y/(Y-1)) / 1.96, Y = 15. The 0.1-year level uses the
fixed-level draws (no refit there; see code/kappa_level.py).
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
Y = 15
F = tdist.ppf(0.975, Y - 1) * np.sqrt(Y / (Y - 1)) / 1.96


def contrasts(kb, rb):
    with np.errstate(invalid="ignore", divide="ignore"):
        db = (kb - rb) / (1 - rb)
    return {"potential_relief": 1 - db, "realized_relief": 1 - kb, "lost_relief": kb - db}


def interval(est, draws):
    lo, hi = np.nanquantile(draws, [0.025, 0.975], axis=-1)
    return est - F * (est - lo), est + F * (hi - est)


# ---- 1. simulation coverage -----------------------------------------------------------------------------
lines = ["# Coverage of contrast intervals (1-year level, refitted levels, widened percentile)", "",
         "| scenario | contrast | truth | mean estimate | coverage | truth below | truth above | mean width |",
         "|---|---|---|---|---|---|---|---|"]
for sc in ["a_regional", "b_local", "c_hetero", "d_mixed"]:
    fs = sorted((ROOT / "sim_out" / sc).glob("boot_*.npz"))
    if not fs:
        continue
    R = [np.load(f) for f in fs]
    tr = np.load(ROOT / f"sim_out/truth_level_{sc}.npz"); j = list(tr["r_years"]).index(1.0)
    tru = contrasts(np.array(tr["kappa_bar"][j]), np.array(tr["rho_bar"][j]))
    est = np.array([r["est"] for r in R]); dr = np.array([r["refit"] for r in R])       # reps x 2, reps x B x 2
    ce = contrasts(est[:, 0], est[:, 1]); cd = contrasts(dr[:, :, 0], dr[:, :, 1])
    for k in ce:
        lo, hi = interval(ce[k], cd[k]); t = float(tru[k])
        lines.append(f"| {sc} | {k} | {t:.3f} | {np.mean(ce[k]):.3f} | {np.mean((lo <= t) & (t <= hi)):.2f} | "
                     f"{np.mean(t < lo):.2f} | {np.mean(t > hi):.2f} | {np.mean(hi - lo):.3f} |")
(ROOT / "sim_out/contrast_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- 2. California --------------------------------------------------------------------------------------
for jf, bf in (("out/level_lodes_2019.json", "out/level_lodes_2019_boot.npz"),
               ("restricted/level_veraset_week.json", "restricted/level_veraset_week_boot.npz")):
    d = json.load(open(ROOT / jf)); z = np.load(ROOT / bf); rY = list(z["r_years"])
    out = {}
    for m, r in enumerate(rY):
        e = d["estimates"][f"cnt_r{r}"]
        ce = contrasts(np.array(e["kappa_bar"]), np.array(e["rho_bar"]))
        src = z["refit"] if r >= 0.3 else z["fixed"]
        cd = contrasts(src[:, m, 0], src[:, m, 1])
        out[f"r{r}"] = {k: {"est": round(float(ce[k]), 4),
                            "ci95": [round(float(v), 4) for v in interval(float(ce[k]), cd[k])],
                            "draws_used": int(np.isfinite(cd[k]).sum())} for k in ce}
    d["contrasts"] = out; d["contrasts_method"] = ("kappa_dec-bar recovered from (kappa-bar, rho-bar) draws; "
                                                   "refitted levels (fixed at r = 0.1); widened percentile")
    json.dump(d, open(ROOT / jf, "w"), indent=1)
    print(jf); [print(" ", r, {k: (v["est"], v["ci95"]) for k, v in o.items()}) for r, o in out.items()]
