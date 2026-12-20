"""Collect the simulation study: estimators against the finite-level truth (and the limit, for contrast).

Usage (from the project root, after pulling sim_out/ from RIS): python code/sim/collect_sim.py
Reads sim_out/<scen>/rep_*.npz, sim_out/truth_level_<scen>.npz, sim_out/truth_<scen>.npz (limit).
Writes sim_out/sim_report.md and sim_out/sim_summary.csv. Synthetic W only: shareable.

Population level: kappa-bar and rho-bar (mean over tracts that travel); bias, RMSE over replicates and the
coverage of the ang25 season-block bootstrap interval. Tract level: RMSE of kappa_i, averaged over tracts.
Targets: truth at r = 1 and r = 10 years; 'limit' = the first-order MRV limit (sim_out/truth_<scen>.npz).
"""
from pathlib import Path
import numpy as np, pandas as pd

root = Path.cwd() / "sim_out"
SCEN = ["a_regional", "b_local", "c_hetero", "d_mixed"]
EST = {"ang25": "angdec25", "ang50": "angdec50", "ang100": "angdec100", "cnt1": "cntdec1",
       "gpd1": "gpddec1", "gpd10": "gpddec10", "lvl1": "lvldec1", "cntg1": "cntgdec1"}
rows, lines = [], ["# Simulation study: finite-level kappa(x) and rho(x)", ""]
for sc in SCEN:
    fs = sorted((root / sc).glob("rep_*.npz"))
    ft = root / f"truth_level_{sc}.npz"
    if not fs or not ft.exists():
        continue
    tr = np.load(ft); rY = list(tr["r_years"]); lim = np.load(root / f"truth_{sc}.npz")
    reps = [np.load(f) for f in fs]
    trav = np.isfinite(tr["kappa"][:, 0])
    targ = {"1y": rY.index(1.0), "10y": rY.index(10.0)}
    kl, il = lim["kappa"][trav].mean(), lim["kappa_ind"][trav].mean()
    tb = {"limit": (kl, (kl - il) / (1 - il))}
    for t, j in targ.items():
        tb[t] = (tr["kappa_bar"][j], tr["rho_bar"][j])
    lines += [f"## {sc}  ({len(reps)} replicates; truth from {int(tr['years'])} simulated years)", "",
              "True values: " + "; ".join(f"{t}: kappa-bar {v[0]:.3f}, rho-bar {v[1]:.3f}" for t, v in tb.items()), "",
              "| estimator | target | kappa-bar mean | bias | RMSE | rho-bar mean | bias | RMSE | tract RMSE kappa |",
              "|---|---|---|---|---|---|---|---|---|"]
    for est, dec in EST.items():
        kb = np.array([r[f"bar_{est}"][0] for r in reps]); rb = np.array([r[f"bar_{est}"][1] for r in reps])
        K = np.array([r[est] for r in reps])                          # reps x n
        for t in ("1y", "10y", "limit"):
            tk, trh = tb[t]
            ktr = lim["kappa"] if t == "limit" else tr["kappa"][:, targ[t]]
            ok = trav & np.isfinite(ktr)
            trm = np.sqrt(np.nanmean((K[:, ok] - ktr[ok]) ** 2, 0)).mean()
            row = dict(scenario=sc, estimator=est, target=t, kappa_true=tk, kappa_mean=np.nanmean(kb),
                       kappa_bias=np.nanmean(kb) - tk, kappa_rmse=np.sqrt(np.nanmean((kb - tk) ** 2)),
                       rho_true=trh, rho_mean=np.nanmean(rb), rho_bias=np.nanmean(rb) - trh,
                       rho_rmse=np.sqrt(np.nanmean((rb - trh) ** 2)), tract_rmse_kappa=trm, reps=len(reps))
            rows.append(row)
            lines.append(f"| {est} | {t} | {row['kappa_mean']:.3f} | {row['kappa_bias']:+.3f} | {row['kappa_rmse']:.3f} | "
                         f"{row['rho_mean']:.3f} | {row['rho_bias']:+.3f} | {row['rho_rmse']:.3f} | {trm:.3f} |")
    for lab, sfx in (("ang25", ""), ("lvl1", "_lvl1"), ("cnt1", "_cnt1"), ("cntg1", "_cntg1")):
        if f"ci_kappa{sfx}" not in reps[0].files:
            continue
        ck = np.array([r[f"ci_kappa{sfx}"] for r in reps]); cr = np.array([r[f"ci_rho{sfx}"] for r in reps])
        cov = {t: (np.mean((ck[:, 0] <= v[0]) & (v[0] <= ck[:, 1])), np.mean((cr[:, 0] <= v[1]) & (v[1] <= cr[:, 1])))
               for t, v in tb.items()}
        lines += ["", f"Coverage of the {lab} season-block bootstrap 95% interval: " +
                  "; ".join(f"{t}: kappa-bar {c[0]:.2f}, rho-bar {c[1]:.2f}" for t, c in cov.items())]
        for t, c in cov.items():
            rows.append(dict(scenario=sc, estimator=lab, target=t, cover_kappa=c[0], cover_rho=c[1], reps=len(reps)))
    lines += [
              f"Mean seconds per replicate: {np.mean([float(r['seconds']) for r in reps]):.1f}", ""]
pd.DataFrame(rows).to_csv(root / "sim_summary.csv", index=False)
(root / "sim_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
