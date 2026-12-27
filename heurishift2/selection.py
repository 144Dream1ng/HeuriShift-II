"""Selection and quality check (section 5). Weights are integers in hundredths."""
from bisect import bisect_left

import numpy as np

from . import config as C
from .search import run


def allowed_failures(problems):
    """Six of 2,000, scaled down for rehearsals on other sample sizes."""
    count, of = C.SELECT_FAILURES
    return problems*count//of


def best_weight(runs, weights, allowed):
    """Rule 2 for one formula: fewest expansions among weights with acceptable quality.

    The plan does not name a tie-break; the smaller, more conservative weight is used."""
    failures, score = runs.failed.sum(-1), runs.log_expanded.mean(-1)
    valid = [k for k in range(len(weights)) if failures[k] <= allowed]
    return min(valid, key=lambda k: (score[k], weights[k])) if valid else None


def choose(runs, weights, complexity, allowed):
    """Rules 1-3. runs is indexed [candidate, weight, problem]. Returns indices or None."""
    best = {c: best_weight(runs[c], weights, allowed) for c in range(len(complexity))}
    logs = {c: runs[c, k].log_expanded for c, k in best.items() if k is not None}
    if not logs:
        return None
    leader = min(logs, key=lambda c: (logs[c].mean(), c))
    close = []
    for c, values in logs.items():
        d = values-logs[leader]
        if d.mean() <= d.std(ddof=1)/np.sqrt(len(d)):
            close.append(c)
    pick = min(close, key=lambda c: (complexity[c], logs[c].mean(), c))
    return dict(candidate=pick, weight=weights[best[pick]], leader=leader,
                within_one_se=len(close), eligible=len(logs))


def fine_weights(weight, grid=C.GRID):
    """Rule 4: hundredths between the grid neighbours of the chosen weight, inclusive."""
    i = bisect_left(grid, weight)
    return list(range(grid[max(i-1, 0)], grid[min(i+1, len(grid)-1)]+1))


def refine(problems, equation, weight, allowed, jobs):
    weights = fine_weights(weight)
    runs = run(problems, [equation], weights, jobs=jobs)[0]
    k = best_weight(runs, weights, allowed)
    return weights[k], int(runs.failed[k].sum()), runs[k]


def check_quality(problems, equation, weight, limit, jobs):
    """Lower w by 0.05 at most three times until the failure limit holds."""
    history = []
    for _ in range(1+C.QUALITY_RETRIES):
        failures = int(run(problems, [equation], [weight], jobs=jobs).failed.sum())
        history.append(dict(weight=weight, failures=failures))
        if failures <= limit:
            return dict(weight=weight, passed=True, history=history)
        if len(history) <= C.QUALITY_RETRIES:
            weight -= C.QUALITY_STEP
    return dict(weight=weight, passed=False, history=history)
