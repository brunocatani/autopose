"""Minimal CMA-ES (Hansen's standard (mu/mu_w, lambda) with rank-one and rank-mu updates)."""
import numpy as np


def minimize(f, x0, sigma, iterations=150, popsize=None, rng=None, callback=None):
    rng = rng or np.random.default_rng()
    n = len(x0)
    lam = popsize or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean = np.array(x0, float)
    sig = np.broadcast_to(np.asarray(sigma, float), (n,)).copy()
    scale = sig.copy()
    sigma_g = 1.0
    c = np.eye(n)
    pc = np.zeros(n)
    ps = np.zeros(n)
    best_x, best_f = mean.copy(), f(mean)
    for gen in range(iterations):
        vals, vecs = np.linalg.eigh(c)
        vals = np.maximum(vals, 1e-20)
        bd = vecs * np.sqrt(vals)
        z = rng.standard_normal((lam, n))
        y = z @ bd.T
        xs = mean + sigma_g * y * scale
        fs = np.array([f(x) for x in xs])
        order = np.argsort(fs)
        if fs[order[0]] < best_f:
            best_f, best_x = float(fs[order[0]]), xs[order[0]].copy()
        yw = (w[:, None] * y[order[:mu]]).sum(0)
        mean = mean + sigma_g * yw * scale
        invsqrt = vecs @ np.diag(1 / np.sqrt(vals)) @ vecs.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrt @ yw
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        yk = y[order[:mu]]
        c = (1 - c1 - cmu) * c + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * c) + cmu * (w[:, None] * yk).T @ yk
        sigma_g *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        if callback:
            callback(gen, best_f, best_x)
        if sigma_g * scale.max() < 1e-4:
            break
    return best_x, best_f
