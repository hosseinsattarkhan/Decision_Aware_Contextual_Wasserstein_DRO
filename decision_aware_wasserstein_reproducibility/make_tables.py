"""Print the numbers behind Tables 3-6 of the paper from results/ (or reference/)."""
import csv, sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"
rows = list(csv.DictReader((src / "results.csv").open()))
con = list(csv.DictReader((src / "contrasts.csv").open()))
print("Table 3: mean conditional expected regret (32 instances)")
print("shift   NLL r=0   NLL r=.15   DA r=0   DA r=.15")
for s in ("0.0", "0.7", "1.4"):
    cells = []
    for method, rho in (("nll", "0.0"), ("nll", "0.15"), ("da", "0.0"), ("da", "0.15")):
        v = [float(r["mean_regret"]) for r in rows if r["shift"] == s and r["method"] == method and r["rho"] == rho]
        cells.append(f"{np.mean(v):.4f}")
    print(s.ljust(8), "  ".join(cells))
def show(title, contrast, metric, rho=None):
    print("\n" + title)
    for r in con:
        if r["contrast"] == contrast and r["metric"] == metric and (rho is None or r["rho"] == rho):
            print(f'shift {r["shift"]}: {float(r["mean_delta"]):+.4f}  95% CI [{float(r["ci_low"]):+.4f}, {float(r["ci_high"]):+.4f}]  favorable {r["da_better"]}/32')
show("Table 4: DA - NLL regret at rho = 0.15", "da_minus_nll", "mean_regret", "0.15")
show("Table 5: DA - NLL KL divergence", "da_minus_nll", "mean_kl", "0.15")
show("Table 6 (NLL): regret change, rho 0.15 minus 0", "nll_rho15_minus_rho0", "mean_regret")
show("Table 6 (DA): regret change, rho 0.15 minus 0", "da_rho15_minus_rho0", "mean_regret")
