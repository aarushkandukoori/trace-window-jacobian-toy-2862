# Trace Window Length and Online Jacobian Quality

A pure-Python toy that sweeps how many recent evaluations of a rank-based optimizer are used to fit a local Jacobian, and shows how fit quality and the resulting damped Gauss-Newton step change with and without noise on a synthetic residual problem.

Inspired by Yu et al., JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization (arXiv:2608.22862). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/trace-window-jacobian-toy-2862/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Problem dimension (number of variables) | 10 |
| Number of random seeds | 20 |
| Best window, no noise (evaluations) | 40 |
| Median Jacobian error at best window, no noise | 0.1442 |
| Median Jacobian error at W = 11, no noise | 0.533 |
| Median f ratio after step, best window, no noise | 0.06577 |
| Median f ratio after step, exact Jacobian, no noise | 0.05721 |
| Best window, noisy (evaluations) | 160 |
| Median Jacobian error at best window, noisy | 0.3107 |
| Median Jacobian error at W = 11, noisy | 5.896 |
| Median f ratio after step, best window, noisy | 0.1412 |
| Median f ratio after step, exact Jacobian, noisy | 0.04462 |

- In this toy run without noise, the median Jacobian error was lowest at a middle window of W = 40 (0.1442). It was higher for both short windows (0.7284 at W = 6) and long windows (0.3906 at W = 320).
- With noisy evaluations (noise sd 0.05), the window with the lowest median error moved longer, to W = 160 (0.3107). Short windows were much worse, from 1.311 at W = 6 to 1.591 at W = 16, with a spike to 5.896 at W = 11.
- Without noise, one damped Gauss-Newton step from the best-window fit gave a median f ratio of 0.06577, close to 0.05721 for the same step with the exact Jacobian.
- With noise, the best-window step gave a median f ratio of 0.1412, compared with 0.04462 using the exact Jacobian. So the noisy fit left a clear gap.
- The lowest-error window was not always the best one for the step. Without noise, the smallest median f ratio (0.04776) came at W = 80, not at W = 40.

## Limits

- This is a toy illustration on synthetic data the code generates (one nonlinear residual problem, d = 10). It is not the paper's data or setting.
- It uses only 20 seeds, one simple rank-based evolution strategy, and one noise level (sd 0.05). Results are medians and may change with other settings.
- It does not test or reproduce the method in the paper. It only illustrates the general idea that window length affects Jacobian quality.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
