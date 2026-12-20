"""Coverage of season-block bootstrap intervals for the counting estimator (cntg1), from sim_boot.py output.

Usage (from the project root, after pulling sim_out/<scenario>/boot_*.npz from RIS): python code/sim/collect_boot.py
Writes sim_out/boot_report.md and sim_out/boot_summary.csv. Synthetic W only: shareable.

For each scenario, quantity (kappa-bar, rho-bar) and bootstrap version (levels refitted in each draw, or held
fixed), it reports the ratio of the mean bootstrap standard error to the Monte Carlo standard deviation of the
estimate, and the coverage and mean width of five 95% intervals with Y = 15 season blocks:
  percentile   (q.025, q.975) of the draws
  basic        (2 est - q.975, 2 est - q.025)
  normal       est +/- 1.96 se
  t-inflated   est +/- t_{Y-1, .975} sqrt{Y/(Y-1)} se   (small-sample correction for Y blocks)
  basic-infl   basic interval with both arms scaled by t_{Y-1, .975} sqrt{Y/(Y-1)} / 1.96
  perc-infl    percentile interval with both arms (around the estimate) scaled the same way
  BC           bias-corrected percentile: quantiles Phi(2 z0 +/- 1.96), z0 = Phi^{-1}(share of draws < estimate)
  BC-infl      BC with 1.96 replaced by t_{Y-1, .975} sqrt{Y/(Y-1)}
The target is the finite-level truth at the 1-year level (sim_out/truth_level_<scenario>.npz).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist, norm

root = Path.cwd() / "sim_out"
SCEN = ["a_regional", "b_local", "c_hetero", "d_mixed"]
Y = 15
INFL = tdist.ppf(0.975, Y - 1) * np.sqrt(Y / (Y - 1))


def intervals(est, draws):
    q = np.nanquantile(draws, [0.025, 0.975], axis=1).T            # reps x 2
    se = np.nanstd(draws, axis=1, ddof=1)
    lo_b, hi_b = 2 * est - q[:, 1], 2 * est - q[:, 0]
    f = INFL / 1.96
    z0 = norm.ppf(np.clip(np.nanmean(draws < est[:, None], 1), 1e-3, 1 - 1e-3))
    bc = lambda zc: (np.array([np.nanquantile(d, norm.cdf(2 * z - zc)) for d, z in zip(draws, z0)]),
                     np.array([np.nanquantile(d, norm.cdf(2 * z + zc)) for d, z in zip(draws, z0)]))
    out = {"percentile": (q[:, 0], q[:, 1]), "basic": (lo_b, hi_b), "normal": (est - 1.96 * se, est + 1.96 * se),
            "t-inflated": (est - INFL * se, est + INFL * se),
            "basic-infl": (est - f * (est - lo_b), est + f * (hi_b - est)),
            "perc-infl": (est - f * (est - q[:, 0]), est + f * (q[:, 1] - est)), "BC": bc(1.96), "BC-infl": bc(INFL)}
    return out, se


rows, lines = [], ["# Bootstrap calibration of the counting estimator (1-year level)", "",
                   f"Y = {Y} season blocks; inflation factor t_(Y-1) sqrt(Y/(Y-1)) = {INFL:.3f} (vs 1.96).", ""]
for sc in SCEN:
    fs = sorted((root / sc).glob("boot_*.npz"))
    ft = root / f"truth_level_{sc}.npz"
    if not fs or not ft.exists():
        continue
    R = [np.load(f) for f in fs]
    tr = np.load(ft); j = list(tr["r_years"]).index(1.0)
    truth = (float(tr["kappa_bar"][j]), float(tr["rho_bar"][j]))
    est = np.array([r["est"] for r in R])
    lines += [f"## {sc} ({len(R)} replicates; truth kappa-bar {truth[0]:.3f}, rho-bar {truth[1]:.3f})", "",
              "| quantity | bootstrap | se / sd | percentile | basic | normal | t-inflated | basic-infl | perc-infl | BC | BC-infl |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for q, name in enumerate(("kappa-bar", "rho-bar")):
        sd = est[:, q].std(ddof=1)
        for ver in ("refit", "fixed"):
            draws = np.array([r[ver][:, q] for r in R])
            iv, se = intervals(est[:, q], draws)
            cells = []
            for lab, (lo, hi) in iv.items():
                cov = np.mean((lo <= truth[q]) & (truth[q] <= hi)); wid = np.mean(hi - lo)
                miss_lo = np.mean(truth[q] < lo); miss_hi = np.mean(truth[q] > hi)
                rows.append(dict(scenario=sc, quantity=name, bootstrap=ver, interval=lab, coverage=cov, width=wid,
                                 truth_below=miss_lo, truth_above=miss_hi, se_over_sd=se.mean() / sd, reps=len(R)))
                cells.append(f"{cov:.2f} ({wid:.3f})")
            lines.append(f"| {name} | {ver} | {se.mean() / sd:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "Cells: coverage (mean width). se / sd: mean bootstrap standard error over the Monte Carlo standard "
              "deviation of the estimate.",
              f"Mean seconds per replicate: {np.mean([float(r['seconds']) for r in R]):.0f}", ""]
pd.DataFrame(rows).to_csv(root / "boot_summary.csv", index=False)
(root / "boot_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
