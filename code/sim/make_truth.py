"""True kappa, kappa_ind and rho for each scenario (Monte Carlo over the bounded angle law).
Usage: python make_truth.py [m]   (default m = 200000 draws). Output: sim_out/truth_<scenario>.npz
Paths: run from the project root (Mac: Environmetrics/, RIS: the project folder) with inputs/ holding
tracts.csv and baseline_od.csv (public; copied from smoke-mobility-sim)."""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lib as L

root = Path.cwd(); out = root / "sim_out"; out.mkdir(exist_ok=True)
m = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
g, xy, W = L.geometry(root / "inputs")
for k, (name, sc) in enumerate(L.SCEN.items()):
    t0 = time.time()
    tr = L.truth(xy, W, sc, np.random.default_rng(1000 + k), m=m)
    np.savez(out / f"truth_{name}.npz", **tr)
    print(name, json.dumps({"kappa_mean": round(float(tr["kappa"].mean()), 4),
          "kappa_ind_mean": round(float(tr["kappa_ind"].mean()), 4),
          "rho_bar": round(float((tr["kappa"].mean() - tr["kappa_ind"].mean()) / (1 - tr["kappa_ind"].mean())), 4),
          "kappa_p10_p90": [round(float(v), 3) for v in np.quantile(tr["kappa"], [.1, .9])],
          "share_kappa_gt1": round(float((tr["kappa"] > 1).mean()), 3),
          "seconds": round(time.time() - t0, 1)}), flush=True)
