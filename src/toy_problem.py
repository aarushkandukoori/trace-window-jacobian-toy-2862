"""Toy residual problem, a simple rank-based host, and a windowed Jacobian fit.

Toy illustration on synthetic data. It is not the method of any paper. It
builds only the pieces needed for one question: how well does a linear fit on
the last W evaluations of a population optimizer's trace recover the local
Jacobian of a residual map at the current search mean?

Pure Python (standard library only) so it runs on any python3.
"""

import math
import operator
import random


def _dot(a, b):
    """Dot product of two equal-length lists."""
    return sum(map(operator.mul, a, b))


def solve(amat, bmat):
    """Solve amat @ X = bmat by Gaussian elimination with partial pivoting.

    amat is n x n, bmat is n x k (lists of lists). Returns X as n x k.
    """
    n, k = len(amat), len(bmat[0])
    a = [list(amat[i]) + list(bmat[i]) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        piv = a[c][c]
        if abs(piv) < 1e-300:
            piv = a[c][c] = 1e-300
        rowc = a[c]
        for r in range(c + 1, n):
            fct = a[r][c] / piv
            if fct != 0.0:
                rr = a[r]
                for j in range(c, n + k):
                    rr[j] -= fct * rowc[j]
    x = [[0.0] * k for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for t in range(k):
            s = a[i][n + t] - sum(a[i][j] * x[j][t] for j in range(i + 1, n))
            x[i][t] = s / a[i][i]
    return x


class ToyResidualProblem:
    """Synthetic residual map r(x) = A z + beta * (B z)**2, with z = x - x_star.

    The square is elementwise. f(x) = mean_i r_i(x)**2. Columns of A span one
    decade of scale, so the problem is mildly ill-conditioned. The quadratic
    term makes the true Jacobian change with x, so old trace points carry
    slightly wrong slope information about the current point.
    """

    def __init__(self, seed, d=10, m=20, beta=0.3, start_dist=2.0):
        rng = random.Random(seed)
        self.d, self.m, self.beta = d, m, beta
        col = [10.0 ** (-j / (d - 1)) for j in range(d)]
        self.A = [[rng.gauss(0, 1) * col[j] / math.sqrt(m) for j in range(d)]
                  for _ in range(m)]
        self.B = [[rng.gauss(0, 1) / math.sqrt(d) for _ in range(d)]
                  for _ in range(m)]
        self.x_star = [rng.gauss(0, 1) for _ in range(d)]
        u = [rng.gauss(0, 1) for _ in range(d)]
        nu = math.sqrt(_dot(u, u))
        self.x0 = [self.x_star[j] + start_dist * u[j] / nu for j in range(d)]

    def _z(self, x):
        return [xi - si for xi, si in zip(x, self.x_star)]

    def residual(self, x):
        """Noise-free residual vector at x."""
        z = self._z(x)
        return [_dot(a, z) + self.beta * _dot(b, z) ** 2
                for a, b in zip(self.A, self.B)]

    def jacobian(self, x):
        """Exact Jacobian (m x d) of the residual map at x."""
        z = self._z(x)
        jac = []
        for a, b in zip(self.A, self.B):
            c = 2.0 * self.beta * _dot(b, z)
            jac.append([aj + c * bj for aj, bj in zip(a, b)])
        return jac

    def f(self, x):
        """Noise-free objective, mean of squared residuals."""
        r = self.residual(x)
        return _dot(r, r) / self.m


def run_rank_host(prob, rng, noise, gens=40, lam=10, mu=5, sigma0=0.6,
                  decay=0.96):
    """Simple (mu/mu, lambda) evolution strategy that only uses ranks of f.

    Stands in for a generic population host. The step size follows a fixed
    geometric schedule (a toy choice). Observed residuals carry Gaussian noise
    of standard deviation `noise`. Returns the final mean and the full trace
    of (x, observed residual vector) pairs in evaluation order.
    """
    mean = list(prob.x0)
    sigma = sigma0
    trace = []
    for _ in range(gens):
        scored = []
        for _ in range(lam):
            x = [mj + sigma * rng.gauss(0, 1) for mj in mean]
            r_obs = [ri + noise * rng.gauss(0, 1) for ri in prob.residual(x)]
            trace.append((x, r_obs))
            scored.append((_dot(r_obs, r_obs) / prob.m, x))
        scored.sort(key=lambda t: t[0])
        best = [x for _, x in scored[:mu]]
        mean = [sum(c) / mu for c in zip(*best)]
        sigma *= decay
    return mean, trace


def fit_window_jacobian(window, xc, ridge=1e-6):
    """Least-squares fit r(x) ~ r0 + J (x - xc) on a window of trace points.

    A tiny ridge on the slope terms keeps the fit defined when the window has
    fewer than d + 1 points. Returns (J_hat as m x d, r0_hat as length m).
    """
    d = len(xc)
    m = len(window[0][1])
    p = d + 1
    gram = [[0.0] * p for _ in range(p)]
    rhs = [[0.0] * m for _ in range(p)]
    for x, r in window:
        phi = [1.0] + [x[j] - xc[j] for j in range(d)]
        for a in range(p):
            pa = phi[a]
            ga = gram[a]
            for b in range(a, p):
                ga[b] += pa * phi[b]
            rhs[a] = [h + pa * ri for h, ri in zip(rhs[a], r)]
    for a in range(p):
        for b in range(a):
            gram[a][b] = gram[b][a]
    scale = sum(gram[a][a] for a in range(1, p)) / d
    for a in range(1, p):
        gram[a][a] += ridge * scale + 1e-12
    coef = solve(gram, rhs)
    r_hat = list(coef[0])
    j_hat = [[coef[1 + j][i] for j in range(d)] for i in range(m)]
    return j_hat, r_hat


def damped_gn_step(jac, r, damp_frac=1e-3):
    """Damped Gauss-Newton step -(J^T J + mu I)^-1 J^T r.

    mu is damp_frac times the mean diagonal of J^T J (a toy choice).
    """
    d, m = len(jac[0]), len(jac)
    jtj = [[sum(jac[i][a] * jac[i][b] for i in range(m)) for b in range(d)]
           for a in range(d)]
    g = [sum(jac[i][a] * r[i] for i in range(m)) for a in range(d)]
    mu = damp_frac * sum(jtj[a][a] for a in range(d)) / d + 1e-12
    for a in range(d):
        jtj[a][a] += mu
    sol = solve(jtj, [[-ga] for ga in g])
    return [row[0] for row in sol]


def rel_fro_error(j_hat, j_true):
    """Relative Frobenius error ||J_hat - J|| / ||J||."""
    num = sum((a - b) ** 2 for ra, rb in zip(j_hat, j_true)
              for a, b in zip(ra, rb))
    den = sum(b * b for rb in j_true for b in rb)
    return math.sqrt(num / den)
