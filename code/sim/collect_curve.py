"""Coverage of the synchronization-curve intervals (code/sim/sim_curve.py). Run from the project root.

For each scenario and distance: truth (3,000 simulated years at the true 1-year levels), mean estimate, bias, sd,
and coverage of the 95% interval used in the application (percentile of refitted-level bootstrap draws, widened
around the estimate by f = 1.133) and of the plain percentile interval, for rho-bar, chi-bar and rho - chi.
Also the share of replicates whose interval for rho - chi excludes 0.
Writes sim_out/curve_report.md and sim_out/curve_summary.csv.
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist

ROOT = Path.cwd(); Y = 15
F = tdist.ppf(0.975, Y - 1) * np.sqrt(Y / (Y - 1)) / 1.96
NAMES = ["rho", "chi", "rho_minus_chi"]
rows = []
for scen in ("a_regional", "b_local", "c_hetero", "d_mixed"):
    tz = np.load(ROOT / f"sim_out/curve/truth_{scen}.npz"); truth, dists = tz["truth"], tz["dists"]
    files = sorted(glob.glob(str(ROOT / f"sim_out/curve/{scen}/rep_*.npz")))
    if not files:
        continue
    est = np.array([np.load(f)["est"] for f in files])            # R x D x 5
    drw = [np.load(f)["draws"] for f in files]                     # R x (B x D x 5)
    for m, d in enumerate(dists):
        for q, nm in enumerate(NAMES):
            e = est[:, m, q]; tv = truth[m, q]
            lo = np.array([np.nanquantile(x[:, m, q], .025) for x in drw])
            hi = np.array([np.nanquantile(x[:, m, q], .975) for x in drw])
            wlo, whi = e - F * (e - lo), e + F * (hi - e)
            rows.append(dict(scenario=scen, d_km=d, quantity=nm, R=len(e), truth=round(float(tv), 4),
                             mean_est=round(float(np.nanmean(e)), 4), bias=round(float(np.nanmean(e) - tv), 4),
                             sd=round(float(np.nanstd(e)), 4),
                             cover_widened=round(float(np.mean((wlo <= tv) & (tv <= whi))), 3),
                             cover_percentile=round(float(np.mean((lo <= tv) & (tv <= hi))), 3),
                             share_excl_0=round(float(np.mean(wlo > 0)), 3) if nm == "rho_minus_chi" else np.nan))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "sim_out/curve_summary.csv", index=False)
with open(ROOT / "sim_out/curve_report.md", "w") as fh:
    fh.write("# Synchronization-curve simulation (code/sim/sim_curve.py)\n\n")
    fh.write(f"Interval: refitted-level season-block percentile widened by f = {F:.3f}. Truth: 3,000 simulated years.\n\n")
    for nm in NAMES:
        sub = df[df.quantity == nm]
        fh.write(f"## {nm}\n\n" + sub.drop(columns="quantity").to_markdown(index=False) + "\n\n")
print(df.to_string(index=False))
