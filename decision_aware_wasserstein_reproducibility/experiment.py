"""Main experiment: NLL versus decision-aware (DA) training at downstream
Wasserstein radii 0 and 0.15 on 32 independently seeded synthetic instances.

Protocol: seeds 4401-4432; 250 training observations per instance (labels drawn at
shift 0); 700 held-out contexts per shift in {0, 0.7, 1.4}; both predictors are fitted
on the same data and evaluated on the same test contexts; no tuning on test data.

Usage:  python experiment.py [output_directory]      (default: results/)
"""
import sys, json, csv, time
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
from instance import cost_instance
from learning import features, softmax, truth, fit_nll, fit_da, prepare, decision

SEEDS = range(4401, 4433)
SHIFTS = (0.0, 0.7, 1.4)
RHO_DA = 0.15       # radius used for DA training and for the positive-radius evaluation
TAU, ALPHA = 0.5, 0.05
N_TRAIN, N_TEST = 250, 700
KL_TOLERANCE = 0.1


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ci(d):
    d = np.asarray(d)
    h = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean() - h), float(d.mean() + h)]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rows, failures = [], []
    for seed in SEEDS:
        try:
            C, D = cost_instance(seed)
            p0, p1 = prepare(C, D, 0.0), prepare(C, D, RHO_DA)
            rng = np.random.default_rng(seed)
            zt = rng.uniform(-1, 1, N_TRAIN)
            yt = np.array([rng.choice(3, p=p) for p in truth(zt, 0.0)])
            X = features(zt)
            W_nll, _ = fit_nll(X, yt)
            W_da, _, ok = fit_da(X, yt, C, p1, TAU, alpha=ALPHA)
            if not np.all(np.isfinite(W_da)):
                raise ValueError("nonfinite DA weights")
            for shift in SHIFTS:
                rng2 = np.random.default_rng(seed * 100 + int(shift * 10))
                z = rng2.uniform(-1, 1, N_TEST)
                pt = truth(z, shift)
                ec = pt @ C.T                       # true conditional expected costs
                best = ec.min(axis=1)               # risk-neutral oracle
                Xtest = features(z)
                for method, W in (("nll", W_nll), ("da", W_da)):
                    q = softmax(Xtest @ W)
                    kl = np.sum(pt * np.log(np.maximum(pt, 1e-15) / np.maximum(q, 1e-15)), axis=1)
                    for rho, prep in ((0.0, p0), (RHO_DA, p1)):
                        acts = decision(q, prep)
                        reg = ec[np.arange(len(z)), acts] - best
                        rows.append(dict(seed=seed, shift=shift, method=method, rho=rho,
                                         mean_regret=float(reg.mean()), mean_kl=float(kl.mean()),
                                         distinct_actions=int(len(np.unique(acts))),
                                         optimizer_success=ok if method == "da" else True))
            print("done", seed, flush=True)
        except Exception as e:
            failures.append({"seed": seed, "error": str(e)})
            print("FAIL", seed, e, flush=True)
    save(out / "results.csv", rows)
    if failures:
        save(out / "failures.csv", failures)

    contrasts = []
    def paired(shift, rho, metric):
        d = []
        for seed in SEEDS:
            v = {r["method"]: r[metric] for r in rows
                 if r["seed"] == seed and r["shift"] == shift and r["rho"] == rho}
            if len(v) == 2:
                d.append(v["da"] - v["nll"])
        return d
    for shift in SHIFTS:
        for rho in (0.0, RHO_DA):
            for metric in ("mean_regret", "mean_kl"):
                d = paired(shift, rho, metric)
                lo, hi = ci(d)
                contrasts.append(dict(shift=shift, rho=rho, metric=metric, contrast="da_minus_nll",
                                      n=len(d), mean_delta=float(np.mean(d)), ci_low=lo, ci_high=hi,
                                      da_better=int(np.sum(np.array(d) < -1e-9))))
        for method in ("nll", "da"):
            d = []
            for seed in SEEDS:
                v = {r["rho"]: r["mean_regret"] for r in rows
                     if r["seed"] == seed and r["shift"] == shift and r["method"] == method}
                if len(v) == 2:
                    d.append(v[RHO_DA] - v[0.0])
            lo, hi = ci(d)
            contrasts.append(dict(shift=shift, rho=RHO_DA, metric="mean_regret",
                                  contrast=method + "_rho15_minus_rho0", n=len(d),
                                  mean_delta=float(np.mean(d)), ci_low=lo, ci_high=hi,
                                  da_better=int(np.sum(np.array(d) < -1e-9))))
    save(out / "contrasts.csv", contrasts)

    primary = next(r for r in contrasts if r["shift"] == 1.4 and r["rho"] == RHO_DA
                   and r["metric"] == "mean_regret" and r["contrast"] == "da_minus_nll")
    kl = next(r for r in contrasts if r["shift"] == 1.4 and r["rho"] == RHO_DA
              and r["metric"] == "mean_kl" and r["contrast"] == "da_minus_nll")
    met = bool(primary["ci_high"] < 0 and kl["mean_delta"] <= KL_TOLERANCE and not failures)
    summary = dict(prespecified_criterion_met=met, primary=primary, kl=kl, contrasts=contrasts,
                   failed_instances=failures, elapsed_seconds=time.time() - start,
                   cautions=["Synthetic data, not a real-world benchmark",
                             "32 instances from one generator family",
                             "No multiplicity correction for secondary contrasts",
                             "DA trained by exact enumeration of 32 actions; no Benders training"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"criterion_met": met, "primary": primary, "kl": kl}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")
