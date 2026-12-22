"""Entry point for the toy demo. Run from the repo root: python3 src/run_demo.py

Toy illustration on synthetic data. Inspired by Yu et al., "JANUS: Online
Jacobian-Aligned Infill for Black-Box Optimization" (arXiv:2608.22862), whose
abstract describes estimating a local Jacobian from the recent evaluation
trace of a population optimizer. This script does NOT implement that method.
It asks one narrow question with a toy setup: if a local Jacobian is fit by
least squares on the last W evaluations of a simple rank-based host, how does
the quality of the fit depend on W, with and without evaluation noise?
Every setting below (dimension, budget, windows, noise, damping) is this
toy's own choice.

Needs only the Python standard library. matplotlib is used if installed.
"""

import json
import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from toy_problem import (ToyResidualProblem, damped_gn_step,  # noqa: E402
                         fit_window_jacobian, rel_fro_error, run_rank_host)
from plotting import make_figure  # noqa: E402

D, M = 10, 20                       # toy dimension and number of residuals
N_SEEDS = 20                        # independent problems per condition
WINDOWS = [6, 11, 16, 24, 40, 80, 160, 320]   # last W evaluations used
CONDITIONS = [("clean", "no noise", 0.0),
              ("noisy", "noise sd 0.05", 0.05)]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")


def _add(x, s):
    """Elementwise x + s for two lists."""
    return [a + b for a, b in zip(x, s)]


def evaluate_condition(noise, cond_idx):
    """Run all seeds for one noise level.

    Returns per-window median Jacobian error, per-window median f ratio after
    a damped Gauss-Newton step from the fitted model, and the median f ratio
    of the same step built from the exact Jacobian and residual (reference).
    """
    errs = {w: [] for w in WINDOWS}
    ratios = {w: [] for w in WINDOWS}
    exact = []
    for s in range(N_SEEDS):
        prob = ToyResidualProblem(seed=100 + s, d=D, m=M)
        rng = random.Random(5000 + 31 * s + cond_idx)
        xc, trace = run_rank_host(prob, rng, noise)
        j_true = prob.jacobian(xc)
        f0 = prob.f(xc)
        step_exact = damped_gn_step(j_true, prob.residual(xc))
        exact.append(prob.f(_add(xc, step_exact)) / f0)
        for w in WINDOWS:
            j_hat, r_hat = fit_window_jacobian(trace[-w:], xc)
            errs[w].append(rel_fro_error(j_hat, j_true))
            step = damped_gn_step(j_hat, r_hat)
            ratios[w].append(prob.f(_add(xc, step)) / f0)
    med_err = [statistics.median(errs[w]) for w in WINDOWS]
    med_ratio = [statistics.median(ratios[w]) for w in WINDOWS]
    return med_err, med_ratio, statistics.median(exact)


def _num(v):
    """Round to 4 significant digits for the JSON file."""
    return float(f"{v:.4g}") if math.isfinite(v) else str(v)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    results = {"dim": D, "seeds": N_SEEDS}
    curves, refs, table = [], [], {}
    for idx, (key, label, noise) in enumerate(CONDITIONS):
        med_err, med_ratio, exact = evaluate_condition(noise, idx)
        best_i = min(range(len(WINDOWS)), key=lambda i: med_err[i])
        results[key + "_best_w"] = WINDOWS[best_i]
        results[key + "_err_best"] = _num(med_err[best_i])
        results[key + "_err_w11"] = _num(med_err[WINDOWS.index(11)])
        results[key + "_ratio_best"] = _num(med_ratio[best_i])
        results[key + "_ratio_exact"] = _num(exact)
        curves.append((label, med_err, med_ratio))
        refs.append(exact)
        table[key] = (med_err, med_ratio)

    print("Toy illustration on synthetic data (d = %d, %d seeds)." % (D, N_SEEDS))
    print("Medians over seeds. err = relative Jacobian error at the final mean.")
    print("ratio = f(after damped Gauss-Newton step) / f(before).")
    print("%5s %10s %12s %10s %12s" % ("W", "clean_err", "clean_ratio",
                                      "noisy_err", "noisy_ratio"))
    for i, w in enumerate(WINDOWS):
        print("%5d %10.4g %12.4g %10.4g %12.4g" % (
            w, table["clean"][0][i], table["clean"][1][i],
            table["noisy"][0][i], table["noisy"][1][i]))
    for key, label, _ in CONDITIONS:
        print("%s: lowest median Jacobian error at W = %d (err %.4g, ratio %.4g)."
              " Same step with exact Jacobian: ratio %.4g." % (
                  label, results[key + "_best_w"], results[key + "_err_best"],
                  results[key + "_ratio_best"], results[key + "_ratio_exact"]))

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    backend = make_figure(os.path.join(OUT, "figure.png"), WINDOWS, curves,
                          refs, D)
    print("Wrote results/results.json and results/figure.png (figure via %s)."
          % backend)
    print("Total time %.1f s." % (time.time() - t0))


if __name__ == "__main__":
    main()
