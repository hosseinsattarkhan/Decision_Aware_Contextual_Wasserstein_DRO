"""Compare regenerated outputs in results/ with the archived reference/ outputs.

Usage:  python audit.py [tolerance]       (default tolerance: 1e-5)

Optimizer (L-BFGS-B) paths depend slightly on the BLAS and SciPy build, so values
reproduced on a different platform agree with the archived outputs up to numerical
noise (observed: below 1e-5) while all counts, signs, and confidence-interval
conclusions are unchanged. On the original platform the agreement is within 1e-9.
"""
import csv, json, sys
from pathlib import Path

root = Path(__file__).resolve().parent
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
report, ok = {}, True
for name in ("results.csv", "contrasts.csv"):
    a = list(csv.DictReader((root / "reference" / name).open()))
    b = list(csv.DictReader((root / "results" / name).open()))
    assert len(a) == len(b), f"{name}: row counts differ"
    worst, bad = 0.0, []
    for i, (x, y) in enumerate(zip(a, b)):
        for k in x:
            try:
                d = abs(float(x[k]) - float(y[k]))
                worst = max(worst, d)
                if d > tol:
                    bad.append((i, k, x[k], y[k]))
            except ValueError:
                if x[k] != y[k]:
                    bad.append((i, k, x[k], y[k]))
    report[name] = dict(rows=len(a), max_abs_difference=worst, within_tolerance=not bad, mismatches=bad[:10])
    ok &= not bad
print(json.dumps(report, indent=2))
sys.exit(0 if ok else 1)
