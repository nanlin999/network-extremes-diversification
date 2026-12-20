"""Day-1 summary figure: (a) chi(u) vs distance, (b) regional GPD shape by 1-degree cell,
(c) declustered episodes per tract by threshold. Output: out/day1_fig.png"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = pd.read_csv(ROOT / "out/day1_dep.csv")
R = pd.read_csv(ROOT / "out/day1_tails_region.csv")
T = pd.read_csv(ROOT / "out/day1_tails_tract.csv")
mid = np.array([np.sqrt(max(float(a), 1.0) * float(b)) for a, b in (s.split("-") for s in D.bin_km)])

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
cols = {"98": "#9ecae1", "99": "#4292c6", "995": "#08306b"}
for tag, c in cols.items():
    ax[0].plot(mid, D[f"chi_{tag}"], "o-", color=c, label=f"u = 0.{tag}")
    ax[0].fill_between(mid, D[f"chi_{tag}_lo"], D[f"chi_{tag}_hi"], color=c, alpha=.15, lw=0)
ax[0].set_xscale("log"); ax[0].set_ylim(0, 1); ax[0].set_xlabel("distance between tracts (km)")
ax[0].set_ylabel(r"$\chi(u)$"); ax[0].legend(frameon=False)
ax[0].set_title("(a) Extremal dependence, 95% year-block bootstrap", fontsize=10)

sc = ax[1].scatter(R.lon, R.lat, c=R.xi, s=12 + R.n_tracts / 4, cmap="RdBu_r", vmin=-0.6, vmax=0.6,
                   edgecolor="k", lw=.3)
plt.colorbar(sc, ax=ax[1], label=r"pooled GPD shape $\hat\xi$")
ax[1].set_xlabel("longitude"); ax[1].set_ylabel("latitude"); ax[1].set_aspect(1.2)
ax[1].set_title("(b) Tail shape by 1° cell (size = tracts)", fontsize=10)

for q, c in [(80, "#74c476"), (90, "#31a354"), (95, "#006d2c")]:
    ax[2].hist(T[f"nclus{q}"], bins=np.arange(0, 45), histtype="step", lw=1.6, color=c,
               label=f"> {q}th pct of positive days (median {T[f'u{q}'].median():.1f} µg/m³)")
ax[2].axvspan(20, 30, color="grey", alpha=.15, label="brief's target 20–30")
ax[2].set_xlabel("declustered episodes per tract, 2006–2020"); ax[2].set_ylabel("tracts")
ax[2].legend(frameon=False, fontsize=8); ax[2].set_title("(c) Events per tract", fontsize=10)
fig.tight_layout(); fig.savefig(ROOT / "out/day1_fig.png", dpi=150)
print("saved")
