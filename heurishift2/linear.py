"""Sparse linear baseline: 25 feature subsets per penalty (section 4)."""
from itertools import combinations

import numpy as np

from .config import FEATURES, PENALTIES
from .formula import loss, parse


def fit(x, y, penalty, rounds=200):
    """Least squares with weight `penalty` on overestimated rows, repeated until they settle.

    The loss is convex and piecewise quadratic, so a repeated active set is the optimum."""
    a = np.column_stack([np.ones(len(x)), x])
    over = np.zeros(len(x), bool)
    for _ in range(rounds):
        weight = np.where(over, float(penalty), 1.)
        weighted = a*weight[:, None]
        beta = np.linalg.solve(a.T@weighted, weighted.T@y)
        now = a@beta > y
        if penalty == 1 or np.array_equal(now, over):
            return beta
        over = now
    raise RuntimeError("reweighted least squares did not settle")


def text(beta, subset):
    return " + ".join([repr(float(beta[0]))]
                      + [f"{float(b)!r} * x{j}" for b, j in zip(beta[1:], subset)])


def candidates(x, y):
    out = []
    for penalty in PENALTIES:
        for size in (1, 2, 3):
            for subset in combinations(range(len(FEATURES)), size):
                f = parse(text(fit(x[:, subset], y, penalty), subset))
                out.append(dict(method="LIN", penalty=penalty, seed="", equation=f.text,
                                complexity=f.complexity, train_loss=loss(f(x), y, penalty)))
    return out
