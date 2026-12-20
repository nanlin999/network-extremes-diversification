"""Figures for the manuscript draft (manuscript/figs/). Run from Environmetrics/.
fig_sim_truth.pdf : true population kappa-bar(x) and decoupled kappa-bar_dec(x) by return period, 4 scenarios
fig_ca.pdf        : California kappa-bar(x) (counted, 95% season-block CI) and decoupled benchmark, LODES and
                    Veraset routines (population-level summaries only; no tract-level Veraset quantities)
Palette: dataviz default slots 1-2 (blue #257de0, orange #f47230), validated for light surfaces."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B, O, G, TX = "#257de0", "#f47230", "#9a9a9a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TX, "xtick.color": "#555555",
                     "ytick.color": "#555555", "axes.spines.top": False, "axes.spines.right": False})
out = Path("manuscript/figs")

names = {"a_regional": "(a) regional", "b_local": "(b) local", "c_hetero": "(c) unequal tails", "d_mixed": "(d) mixed"}
fig, axs = plt.subplots(1, 4, figsize=(9.5, 2.6), sharey=True)
for ax, (s, lab) in zip(axs, names.items()):
    t = np.load(f"sim_out/truth_level_{s}.npz"); lim = np.load(f"sim_out/truth_{s}.npz"); r = t["r_years"]
    trav = np.isfinite(t["kappa"][:, 0])
    ax.plot(r, t["kappa_bar"], "-o", color=B, lw=2, ms=4); ax.plot(r, t["kappa_dec_bar"], "-s", color=O, lw=2, ms=4)
    ax.axhline(lim["kappa"][trav].mean(), color=G, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_title(lab, fontsize=9, color=TX); ax.set_xlabel("return period (years)"); ax.grid(axis="y", color="#eeeeee")
axs[0].set_ylabel(r"population mean $\bar\kappa(x)$")
ta = np.load("sim_out/truth_level_a_regional.npz")
axs[0].text(0.12, ta["kappa_bar"][0] - 0.03, "routine", color=TX, fontsize=8)
axs[0].text(0.12, ta["kappa_dec_bar"][0] + 0.02, "decoupled", color=TX, fontsize=8)
tb = np.load("sim_out/truth_b_local.npz")["kappa"]; axs[1].text(0.12, np.nanmean(tb[np.isfinite(np.load("sim_out/truth_level_b_local.npz")["kappa"][:, 0])]) + 0.008, "limit (first order)", color="#666666", fontsize=8)
fig.tight_layout(); fig.savefig(out / "fig_sim_truth.pdf"); fig.savefig(out / "fig_sim_truth.png", dpi=150)

fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, (f, lab) in zip(axs, (("out/level_lodes_2019.json", "LODES 2019 routines"),
                              ("restricted/level_veraset_week.json", "Veraset 2020 routines"))):
    d = json.load(open(f))["estimates"]; rs = [0.1, 0.3, 1.0, 3.0]
    k = np.array([d[f"cnt_r{r}"]["kappa_bar"] for r in rs]); rho = np.array([d[f"cnt_r{r}"]["rho_bar"] for r in rs])
    ci = np.array([d[f"cnt_r{r}"]["boot95"]["kappa_bar"] for r in rs]); kd = (k - rho) / (1 - rho)
    ax.errorbar(rs, k, yerr=[k - ci[:, 0], ci[:, 1] - k], fmt="-o", color=B, lw=2, ms=4, capsize=2)
    ax.plot(rs, kd, "-s", color=O, lw=2, ms=4)
    ax.set_xscale("log"); ax.set_xticks(rs); ax.set_xticklabels(["0.1", "0.3", "1", "3"])
    ax.set_title(lab, fontsize=9, color=TX); ax.set_xlabel("return period (years)"); ax.grid(axis="y", color="#eeeeee")
    ax.text(3.3, k[-1], "observed", color=TX, fontsize=8, va="center"); ax.text(3.3, kd[-1], "decoupled", color=TX, fontsize=8, va="center")
    ax.set_xlim(0.07, 9)
axs[0].set_ylabel(r"population mean $\bar\kappa(x)$")
fig.tight_layout(); fig.savefig(out / "fig_ca.pdf"); fig.savefig(out / "fig_ca.png", dpi=150)
print("ok")

# fig_map.pdf: LODES 2019 routines only (public data); tract kappa_i at the 1-year level, angular estimator rescaled
# to the counted population mean. Diverging blue (relief) - gray (1) - red (kappa > 1). Tracts: TIGER 2019 (2010 vintage).
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
geo = json.load(open("../human-fire/data/processed/tracts_ca.geojson"))
z = np.load("out/level_lodes_2019_tract.npz", allow_pickle=True)
kmap = dict(zip([str(g) for g in z["geoid"]], z["kappa_map_1y"]))
c0 = np.cos(np.deg2rad(37.0))
polys, vals = [], []
for f in geo["features"]:
    gm, v = f["geometry"], kmap.get(f["properties"]["geoid"], np.nan)
    rings = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
    for poly in rings:
        xy = np.asarray(poly[0]); polys.append(np.c_[xy[:, 0] * c0, xy[:, 1]]); vals.append(v)
vals = np.asarray(vals)
cmap = LinearSegmentedColormap.from_list("div", ["#1f5fa8", "#7fa9d8", "#efefef", "#e58a7f", "#b2182b"])
norm = TwoSlopeNorm(vmin=0.85, vcenter=1.0, vmax=1.15)
views = (("California", None), ("San Francisco Bay Area", (-122.75, -121.6, 37.1, 38.2)),
         ("Los Angeles area", (-118.95, -117.6, 33.6, 34.4)))
fig, axs = plt.subplots(1, 3, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
for ax, (lab, box) in zip(axs, views):
    ax.add_collection(PolyCollection(polys, array=np.clip(vals, 0.85, 1.15), cmap=cmap, norm=norm,
                                     edgecolors="face" if box is None else "#ffffff", linewidths=0.05 if box is None else 0.15))
    if box is None:
        ax.set_xlim(-124.5 * c0, -114.1 * c0); ax.set_ylim(32.5, 42.05)
        for b in views[1:]:
            x0, x1, y0, y1 = b[1]
            ax.plot(np.r_[x0, x1, x1, x0, x0] * c0, [y0, y0, y1, y1, y0], color=TX, lw=0.7)
    else:
        ax.set_xlim(box[0] * c0, box[1] * c0); ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=9, color=TX)
    for sp in ax.spines.values(): sp.set_visible(False)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cb = fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.05, pad=0.04, aspect=40, extend="both")
cb.set_label(r"tract $\hat\kappa_i(x)$ at the 1-year level (below 1: travel lowers the chance of an extreme day)", color=TX)
cb.outline.set_visible(False)
fig.savefig(out / "fig_map.pdf", bbox_inches="tight"); fig.savefig(out / "fig_map.png", dpi=200, bbox_inches="tight")
print("map ok")

# fig_distance.pdf: (left) hypothetical routines (code/distance_routines.py, public data): LODES 2019 home shares, off-home
# time spread over 20 tracts at a set distance; realized vs potential relief at the 1-year level.
# (right) synchronization curve (code/distance_routines.py --K 1, out/sync_curve.json): one destination per tract at
# distance d; rho-bar(x; d) against the pairwise extremogram chi-bar(x; d) at the 1-year level, d <= 200 km.
dr = json.load(open("out/distance_routines.json"))["rows"]
dks = [k for k in dr if k.startswith("d")]; dd = np.array([float(k[1:-2]) for k in dks])
sc = json.load(open("out/sync_curve.json"))["rows"]
cks = [k for k in sc if k.startswith("d") and float(k[1:-2]) <= 200]; cd = np.array([float(k[1:-2]) for k in cks])
fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.9))
ax = axs[0]
real = np.array([100 * dr[k]["r1.0"]["realized_relief"] for k in dks]); pot = np.array([100 * dr[k]["r1.0"]["potential_relief"] for k in dks])
ax.plot(dd, pot, "-s", color=O, lw=2, ms=4); ax.plot(dd, real, "-o", color=B, lw=2, ms=4)
ax.scatter([19], [100 * dr["observed_lodes_2019"]["r1.0"]["realized_relief"]], marker="D", s=30, color=TX, zorder=3)
ax.axhline(0, color="#bbbbbb", lw=0.8); ax.set_xscale("log"); ax.set_xticks(dd); ax.set_xticklabels([f"{int(x)}" for x in dd])
ax.set_xlabel("distance of time away from home (km)"); ax.set_ylabel("reduction in extreme days (%)")
ax.set_title("(a) relief, 1-year level", fontsize=9, color=TX); ax.grid(axis="y", color="#eeeeee")
ax.text(dd[0], pot[0] - 1.8, "potential relief", color=TX, fontsize=8); ax.text(dd[0], real[0] + 2.0, "realized relief", color=TX, fontsize=8)
ax.text(21, 100 * dr["observed_lodes_2019"]["r1.0"]["realized_relief"] - 2.6, "observed", color=TX, fontsize=8)
ax = axs[1]
rho = np.array([sc[k]["r1.0"]["rho_bar"] for k in cks]); chi = np.array([sc[k]["r1.0"]["chi_bar"] for k in cks])
rci = np.array([sc[k]["r1.0"]["refit95_widened"]["rho_bar"] for k in cks]); cci = np.array([sc[k]["r1.0"]["refit95_widened"]["chi_bar"] for k in cks])
ax.fill_between(cd, rci[:, 0], np.minimum(rci[:, 1], 1.25), color=B, alpha=0.15, lw=0)
ax.fill_between(cd, cci[:, 0], cci[:, 1], color=G, alpha=0.25, lw=0)
ax.plot(cd, rho, "-o", color=B, lw=2, ms=4); ax.plot(cd, chi, "-s", color=G, lw=2, ms=4)
ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
ax.set_ylim(0, 1.25); ax.set_xlabel("distance to the destination (km)"); ax.grid(axis="y", color="#eeeeee")
ax.set_title("(b) synchronization curve, 1-year level", fontsize=9, color=TX)
ax.text(5, 1.12, "synchronization", color=TX, fontsize=8); ax.text(5, chi[0] - 0.2, "tail dependence", color=TX, fontsize=8)
fig.tight_layout(); fig.savefig(out / "fig_distance.pdf"); fig.savefig(out / "fig_distance.png", dpi=200)
print("distance ok")
