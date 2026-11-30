# Decision-aware learning for contextual Wasserstein two-stage optimization

Code and archived outputs for the paper **Decision-Aware Learning for Contextual Wasserstein Distributionally Robust Two-Stage Optimization: A Regret–Fidelity Study**.

The experiment compares negative-log-likelihood (NLL) training with realized-cost decision-aware (DA) training of a softmax scenario predictor, evaluated at downstream Wasserstein radii 0 and 0.15, on 32 independently seeded synthetic two-stage facility instances.

## Repository contents

| File or folder | Content |
|---|---|
| `experiment.py` | Main experiment (seeds 4401–4432); writes `results/results.csv`, `results/contrasts.csv`, `results/summary.json`. |
| `instance.py` | Instance generator: five binary first-stage decisions, three customer types, three demand scenarios; exact 32 × 3 action-by-scenario cost table and the ground-cost matrix `D`. |
| `learning.py` | Softmax predictor, NLL and DA objectives, exact finite-support Wasserstein robust action values, and the decision rule. |
| `audit.py` | Compares regenerated outputs with the archived outputs in `reference/`. |
| `make_tables.py` | Prints the numbers behind Tables 3–6 of the paper. |
| `reference/` | Archived outputs used in the paper, and the experimental protocol (`protocol.json`). |
| `figures/` | Figures 1–3 of the paper (regret by shift, instance-level scatter, predictive KL by shift). |
| `data/base_instance.json` | Base facility instance that the generator perturbs. |

## Installation and execution

The code was run with Python 3.12, NumPy 2.5, and SciPy 1.18; any recent Python 3 with NumPy and SciPy (HiGHS-enabled `linprog`, SciPy 1.11 or newer) should work.

```bash
python -m pip install -r requirements.txt
python experiment.py        # about 10 seconds
python audit.py             # compares results/ with reference/
python make_tables.py       # prints Tables 3-6
```

Setting `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` before running removes thread-count effects on the optimizer.

## Experimental design

- **Instances.** Each seed generates a capacitated transportation recourse model with five facilities and three customer types. Capacities and fixed costs are random perturbations of a base instance (factors drawn from 0.70–1.30 and 0.75–1.35, floored at 5 and 3); shipping costs are drawn from U(1, 12) and scenario demands from U(3, 15); unmet demand is penalized at 20 per unit. All 32 first-stage actions are enumerated. The ground-cost matrix is the Euclidean distance between standardized scenario demand vectors, scaled so that its median off-diagonal entry is 1.
- **Data.** Contexts are drawn from U(−1, 1). Scenario labels follow a softmax with logits (2.8z − δ, −2.8z + δ, −0.35). Training uses δ = 0 with 250 observations per instance; testing uses 700 new contexts at each shift δ ∈ {0, 0.7, 1.4}.
- **Learners.** Both learners use the feature map (1, z) and a ridge penalty λ = 0.0005, optimized with L-BFGS-B. DA training uses radius 0.15, temperature τ = 0.5, and NLL weight α = 0.05.
- **Metrics.** Conditional expected regret against the risk-neutral oracle under the true shifted distribution, and the KL divergence from the true to the predicted scenario distribution. Paired Student-t 95% confidence intervals use the 32 instances as independent units.
- **Prespecified criterion.** The upper 95% confidence limit of the DA − NLL regret difference at radius 0.15 and shift 1.4 must be negative, and the mean KL increase must not exceed 0.1.

## Main results

At shift 1.4 and radius 0.15, DA training lowers mean regret by 0.4545 (95% CI −0.8824 to −0.0265; 14 of 32 instances favorable) and raises mean KL by 0.1362, so the prespecified criterion is not met. Mean regret of NLL at radius 0 (1.1524) is lower than that of DA at radius 0.15 (1.3172).

## Reproducibility notes

Values regenerated on the original platform agree with `reference/` within 1e-9. On another platform (Python 3.12, NumPy 2.5, SciPy 1.18) the largest absolute difference observed was 7 × 10⁻⁶, which arises from optimizer iteration paths; counts, signs, and confidence-interval conclusions are identical. `audit.py` therefore uses a tolerance of 1e-5 by default and accepts another tolerance as its first argument. The replay uses the same code and seeds; it is not an independent implementation.

## Scope

All data are synthetic. The true conditional distribution belongs to the softmax family used by the predictors, which favors the likelihood baseline. DA training uses exact enumeration of the 32 actions rather than a Benders master problem. The outputs document one controlled comparison and do not support a claim of general superiority of either learner.

## Citation and license

Archived version: [https://doi.org/10.5281/zenodo.24670779] (see `CITATION.cff`). Released under the MIT License (`LICENSE`).
