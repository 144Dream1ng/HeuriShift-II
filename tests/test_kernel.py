"""Kernel against the slow reference: features, H2, H4, distances and A*."""
from collections import deque
import math
from random import Random

import numpy as np
import pytest

from heurishift2 import config as C
from heurishift2 import kernel, search
from heurishift2.data import label
from heurishift2.formula import parse
import reference

FORMULAS = ["0.84 + 1.13 * x1 + 0.1 * x2", "x1 + sqrtabs(max(x3, 1.0402033))",
            "min(x3, x0) + 1.039543", "x3 - 0.7 * x4"]


def reference_distances(board, start):
    seen, queue = {start}, deque([start])
    while queue:
        for k in board.neighbors(queue.popleft()):
            if k not in seen:
                seen.add(k)
                queue.append(k)
    dist = {k: 0 for k in seen if board.goal(k)}
    queue = deque(dist)
    while queue:
        key = queue.popleft()
        for k in board.neighbors(key):
            if k not in dist:
                dist[k] = dist[key]+1
                queue.append(k)
    return dist


def test_distances_match_reference(components):
    for p in components[:5]:
        keys, dist = label(p.array, p.key)
        assert dict(zip(keys.tolist(), dist.tolist())) \
            == reference_distances(reference.make_board(p.cars), p.key)


def test_features_match_reference(components):
    for p in components:
        board, (keys, _) = reference.make_board(p.cars), label(p.array, p.key)
        sample = keys[::max(1, len(keys)//150)]
        got = kernel.state_features(p.array, sample)
        assert got.tolist() == [reference.features(board, k) for k in sample.tolist()]


def test_zero_weight_finds_the_exact_distance(components):
    """Section 8: with w = 0 the search is uninformed, so every solution must be optimal."""
    rng = Random(1)
    for p in components:
        keys, dist = label(p.array, p.key)
        for i in rng.sample(range(len(keys)), 20):
            q = type(p)(**{**p.__dict__, "key": int(keys[i]), "distance": int(dist[i])})
            for method in ("H4", FORMULAS[1]):
                outcome, _, path = search.solve(q, method, 0)
                assert outcome == kernel.SOLVED and len(path)-1 == dist[i]


@pytest.mark.parametrize("fifo", [False, True])
@pytest.mark.parametrize("rounded", [False, True])
def test_astar_matches_reference(components, fifo, rounded):
    """Same expansions and the same path with real-valued h, for both tie rules."""
    for p in components[:6]:
        board = reference.make_board(p.cars)
        for text in FORMULAS:
            f = parse(text)

            def h(key):
                if board.goal(key):
                    return 0.
                v = max(0., float(f(np.array([reference.features(board, key)], float))[0]))
                return math.floor(v+.5) if rounded else v

            for w in (0.5, 1.0, 1.25):
                expanded, path = reference.astar(board, p.key, h, w, fifo)
                got = search.solve(p, text, round(w*100), fifo, rounded)
                assert got == (kernel.SOLVED, expanded, path)


def test_batch_equals_single_searches(components):
    """State caching across formulas and weights must not change any search."""
    methods, weights = [*FORMULAS, "H2", "H4"], [10, 95, 100, 200]
    runs = search.run(components, methods, weights, jobs=3)
    for m, text in enumerate(methods):
        for k, w in enumerate(weights):
            for i, p in enumerate(components):
                outcome, expanded, path = search.solve(p, text, w)
                assert (runs.outcome[m, k, i], runs.expanded[m, k, i], runs.cost[m, k, i]) \
                    == (outcome, expanded, len(path)-1)


def test_smaller_h_wins_ties():
    f, h, s = np.zeros(8), np.zeros(8), np.zeros(8, np.int32)
    items = [(3., 2., 0), (3., 1., 1), (3., 1., 2), (2., 9., 3), (3., 0., 4)]
    for n, item in enumerate(items):
        kernel.push(f, h, s, n, *item)
    assert [kernel.pop(f, h, s, n) for n in range(5, 0, -1)] == [3, 4, 1, 2, 0]


def test_unfinished_and_nonfinite_searches_are_failures(components):
    p = max(components, key=lambda p: p.states)
    limited = search.run([p], ["0.0 * x0"], [100], limit=3)
    assert limited.outcome[0, 0, 0] == kernel.LIMIT and limited.expanded[0, 0, 0] == 3
    assert limited.failed.all() and limited.unfinished.all()
    broken = search.run([p], ["1.0 / (x4 - x4)"], [100])
    assert broken.outcome[0, 0, 0] == kernel.NONFINITE and broken.failed.all()


def test_workspace_growth_does_not_change_results(components):
    p = max(components, key=lambda p: p.states)
    expected = search.solve(p, "H2", 10)
    codes, ops, vals, sizes = search.compile_methods(["H2"])
    out = [np.zeros((1, 1), t) for t in (np.int8, np.int32, np.int32)]
    for bits in range(8, 20):
        done = kernel.grid_search(p.array, p.key, codes, ops, vals, sizes, np.array([10]), False,
                                  False, C.EXPANSION_LIMIT, 0, kernel.workspace(bits), *out)
        if done == 1:
            break
        assert bits < 19
    assert (out[0][0, 0], out[1][0, 0], out[2][0, 0]) == (0, expected[1], len(expected[2])-1)
