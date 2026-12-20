"""Final 95% intervals for the California estimates (chosen from the bootstrap calibration study, 18 Dec 2026).

Usage: python code/final_intervals.py     (after code/kappa_level.py <routine> --refit for each routine)
Rewrites "boot95" in out/level_lodes_2019.json and restricted/level_veraset_week.json; the earlier
percentile intervals with fixed levels are kept under "boot95_fixed_percentile".

Interval (code/sim/collect_boot.py, sim_out/boot_report.md): season-block bootstrap with the return levels refitted
in every draw, and the percentile interval widened around the estimate by the small-sample factor
f = t_{Y-1, .975} sqrt{Y/(Y-1)} / 1.96 for Y = 15 seasons:  (est - f (est - q.025), est + f (q.975 - est)).
In the simulation this gave 0.94-0.97 coverage for rho-bar and 0.88-0.95 for kappa-bar (fixed-level percentile
intervals: 0.77-0.92 and 0.73-0.91). The 0.1-year level and the angular estimator have no level to refit, so
their fixed-level percentile intervals are widened by the same factor.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
Y = 15
F = tdist.ppf(0.975, Y - 1) * np.sqrt(Y / (Y - 1)) / 1.96

for f in ("out/level_lodes_2019.json", "restricted/level_veraset_week.json"):
    p = ROOT / f; d = json.load(open(p))
    for key, e in d["estimates"].items():
        b = e["boot95"]
        old = b.get("fixed_percentile_input") or {q: b[q] for q in ("kappa_bar", "rho_bar")}
        src = b.get("refit_draws_percentile", old)
        fin = {}
        for q in ("kappa_bar", "rho_bar"):
            lo, hi = src[q]; est = e[q]
            fin[q] = [round(est - F * (est - lo), 4), round(est + F * (hi - est), 4)]
        e["boot95_fixed_percentile"] = old
        b["fixed_percentile_input"] = old
        b.update(fin)
        b["method"] = ("refitted levels, percentile widened by small-sample factor" if "refit_draws_percentile" in b
                       else "fixed levels, percentile widened by small-sample factor")
    d["interval_factor"] = round(float(F), 4)
    json.dump(d, open(p, "w"), indent=1)
    print(f, {k: (v["kappa_bar"], v["boot95"]["kappa_bar"], v["rho_bar"], v["boot95"]["rho_bar"]) for k, v in d["estimates"].items()})
