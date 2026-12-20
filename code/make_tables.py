"""LaTeX tables for the manuscript draft (manuscript/tab_*.tex). Run from Environmetrics/.
tab_ca.tex  : California population summaries (LODES public; Veraset population-level summaries only)
tab_sim.tex : simulation study at the 1-year level (from sim_out/sim_summary.csv)"""
import json
from pathlib import Path
import pandas as pd

out = Path("manuscript")
f3 = lambda v: f"{v:.3f}"
ci = lambda c: f"({c[0]:.3f}, {c[1]:.3f})"

pc = lambda v: f"{100 * v:.1f}"
pci = lambda c: f"({100 * c[0]:.1f}, {100 * c[1]:.1f})"
rows = []
for lab, f in (("LODES 2019", "out/level_lodes_2019.json"), ("Veraset 2020", "restricted/level_veraset_week.json")):
    dd = json.load(open(f)); d = dd["estimates"]; c = dd["contrasts"]        # contrasts: code/contrast_intervals.py
    for r in ("1.0", "3.0"):
        e = d[f"cnt_r{r}"]; pr, lr = c[f"r{r}"]["potential_relief"], c[f"r{r}"]["lost_relief"]
        rows.append(f"{lab} & {r[0]} & {f3(e['kappa_bar'])} {ci(e['boot95']['kappa_bar'])} & "
                    f"{f3(e['rho_bar'])} {ci(e['boot95']['rho_bar'])} & {pc(pr['est'])} {pci(pr['ci95'])} & "
                    f"{pc(lr['est'])} {pci(lr['ci95'])} \\\\")
    e = d["ang25"]
    rows.append(f"{lab} & angular & {f3(e['kappa_bar'])} {ci(e['boot95']['kappa_bar'])} & "
                f"{f3(e['rho_bar'])} {ci(e['boot95']['rho_bar'])} & -- & -- \\\\")
    rows.append(r"\addlinespace")
(out / "tab_ca.tex").write_text(r"""\begin{table}[t]\centering\small
\caption{California, 2006--2020: population-weighted tail diversification $\bar\kappa(x)$, synchronization
$\bar\rho(x)$, potential relief $1-\bar\kappa^{\rm dec}(x)$ and relief lost to synchronization
$\bar\kappa(x)-\bar\kappa^{\rm dec}(x)$ (both in percent) at each tract's $r$-year level of home smoke, with 95\%
season-block bootstrap intervals ($B=300$; return levels refitted in each draw and the percentile interval widened by
the small-sample factor of Section~\ref{sec:estimation}). Counting estimator at the GPD-fitted level; ``angular'' is
the angular estimator ($k=25$), whose estimate of $\bar\rho$ the simulation found reliable. The realized relief is
$1-\bar\kappa(x)$, the potential relief minus the lost relief.}\label{tab:ca}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llcccc@{}}\toprule
Routines & $r$ & $\bar\kappa(x)$ & $\bar\rho(x)$ & potential relief (\%) & lost relief (\%)\\\midrule
""" + "\n".join(rows[:-1]) + "\n" + r"""\bottomrule\end{tabular}
\end{table}
""")

p = Path("sim_out/sim_summary.csv")
if p.exists():
    s = pd.read_csv(p)
    lab = {"a_regional": "(a) regional", "b_local": "(b) local", "c_hetero": "(c) unequal tails", "d_mixed": "(d) mixed"}
    est = [("cntg1", "count, GPD level"), ("cnt1", "count, order stat."), ("ang25", "angular, $k=25$"),
           ("gpd1", "separate GPD fits")]
    pb = Path("sim_out/boot_summary.csv")           # final interval for counting (code/sim/collect_boot.py)
    bs = pd.read_csv(pb) if pb.exists() else None
    lines = []
    for sc, nm in lab.items():
        t = s[(s.scenario == sc) & (s.target == "1y") & s.kappa_true.notna()]
        cov = s[(s.scenario == sc) & (s.target == "1y") & s.cover_kappa.notna()].set_index("estimator") \
            if "cover_kappa" in s else pd.DataFrame()
        first = True
        for e, el in est:
            r = t[t.estimator == e]
            if r.empty:
                continue
            r = r.iloc[0]
            c = cov.loc[e] if e in cov.index else None
            cv = f"{c.cover_kappa:.2f} & {c.cover_rho:.2f}" if c is not None else "-- & --"
            if e == "cntg1" and bs is not None:
                b = bs[(bs.scenario == sc) & (bs.bootstrap == "refit") & (bs.interval == "perc-infl")].set_index("quantity")
                cv = f"{b.loc['kappa-bar', 'coverage']:.2f} & {b.loc['rho-bar', 'coverage']:.2f}"
            head = f"{nm} & {r.kappa_true:.3f} & {r.rho_true:.3f}" if first else " & & "
            lines.append(f"{head} & {el} & {r.kappa_bias:+.3f} & {r.kappa_rmse:.3f} & {r.rho_bias:+.3f} & "
                         f"{r.rho_rmse:.3f} & {r.tract_rmse_kappa:.3f} & {cv} \\\\")
            first = False
        lines.append(r"\addlinespace")
    (out / "tab_sim.tex").write_text(r"""\begin{table}[t]\centering\small
\caption{Simulation study: estimators of $\bar\kappa(x)$ and $\bar\rho(x)$ at the 1-year level, 200 replicates of
15 seasons on 1{,}000 tracts. Truth from 100{,}000 simulated years. Bias and RMSE of the population means;
tract RMSE is the root mean squared error of $\hat\kappa_i$ averaged over tracts; coverage of the 95\%
season-block bootstrap interval ($B=200$): for counting at the GPD level, with the levels refitted in each draw and
the percentile interval widened by the small-sample factor of Section~\ref{sec:estimation}; for the other
estimators, the percentile interval with fixed levels; ``--'' where no interval was computed.}\label{tab:sim}
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcclccccccc@{}}\toprule
Scenario & $\bar\kappa$ & $\bar\rho$ & Estimator & \multicolumn{2}{c}{$\hat{\bar\kappa}$: bias, RMSE} &
\multicolumn{2}{c}{$\hat{\bar\rho}$: bias, RMSE} & tract RMSE & \multicolumn{2}{c}{coverage $\bar\kappa$, $\bar\rho$}\\\midrule
""" + "\n".join(lines[:-1]) + "\n" + r"""\bottomrule\end{tabular}
\end{table}
""")
print("ok")
