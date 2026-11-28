"""Interpretable logistic regression in pure Python (fitted by IRLS).

Deterministic: no random initialisation, fixed iteration cap, ridge penalty.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

from detassure.data import FEATURES


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular system while fitting model")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            if f:
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


@dataclass
class LogisticModel:
    weights: list[float]
    bias: float
    means: list[float]
    stds: list[float]
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    meta: dict = field(default_factory=dict)

    def _standardize(self, x: list[float]) -> list[float]:
        return [(v - m) / s for v, m, s in zip(x, self.means, self.stds)]

    def score(self, x: list[float]) -> float:
        z = self.bias + sum(w * v for w, v in zip(self.weights, self._standardize(x)))
        return _sigmoid(z)

    def scores(self, xs: list[list[float]]) -> list[float]:
        return [self.score(x) for x in xs]

    def to_dict(self) -> dict:
        return {
            "type": "logistic_regression",
            "features": self.features,
            "weights": [round(w, 6) for w in self.weights],
            "bias": round(self.bias, 6),
            "means": [round(v, 6) for v in self.means],
            "stds": [round(v, 6) for v in self.stds],
            "meta": self.meta,
        }

    def artifact_id(self) -> str:
        body = self.to_dict()
        body.pop("meta")
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return "model-" + hashlib.sha256(canon.encode()).hexdigest()[:12]

    def explain(self) -> list[tuple[str, float]]:
        return sorted(zip(self.features, self.weights), key=lambda t: -abs(t[1]))


def fit(xs: list[list[float]], ys: list[int], ridge: float = 1.0,
        max_iter: int = 30, tol: float = 1e-8) -> LogisticModel:
    if not xs or len(xs) != len(ys):
        raise ValueError("xs and ys must be non-empty and the same length")
    if len(set(ys)) < 2:
        raise ValueError("training labels must contain both classes")
    d = len(xs[0])
    n = len(xs)
    means = [sum(x[j] for x in xs) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((x[j] - means[j]) ** 2 for x in xs) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    zs = [[1.0] + [(x[j] - means[j]) / stds[j] for j in range(d)] for x in xs]
    beta = [0.0] * (d + 1)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        grad = [0.0] * (d + 1)
        hess = [[0.0] * (d + 1) for _ in range(d + 1)]
        for z, y in zip(zs, ys):
            p = _sigmoid(sum(b * v for b, v in zip(beta, z)))
            r = y - p
            w = p * (1 - p)
            for i in range(d + 1):
                grad[i] += r * z[i]
                wi = w * z[i]
                row = hess[i]
                for k in range(i, d + 1):
                    row[k] += wi * z[k]
        for i in range(d + 1):
            for k in range(i):
                hess[i][k] = hess[k][i]
        for i in range(1, d + 1):  # do not penalise the intercept
            grad[i] -= ridge * beta[i]
            hess[i][i] += ridge
        step = _solve(hess, grad)
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < tol:
            break
    return LogisticModel(weights=beta[1:], bias=beta[0], means=means, stds=stds,
                         meta={"ridge": ridge, "iterations": iterations, "n_train": n})
