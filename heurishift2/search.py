"""Run the kernel over problems, formulas and weights."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading

import numpy as np

from . import config as C
from . import kernel
from .formula import parse

EXPERTS = {"H2": kernel.H2, "H4": kernel.H4}


@dataclass
class Runs:
    """Arrays indexed [formula, weight, problem]."""
    outcome: np.ndarray
    expanded: np.ndarray
    cost: np.ndarray
    distance: np.ndarray

    @property
    def failed(self):
        """Not optimal. Searches that did not finish count as failures (section 6)."""
        return (self.outcome != kernel.SOLVED) | (self.cost != self.distance)

    @property
    def unfinished(self):
        return self.outcome != kernel.SOLVED

    @property
    def log_expanded(self):
        return np.log(np.maximum(self.expanded, 1))

    def __getitem__(self, index):
        return Runs(self.outcome[index], self.expanded[index], self.cost[index], self.distance)


def compile_methods(equations):
    """'H2', 'H4' or a formula each. Programs are padded into rectangular arrays."""
    empty = np.empty(0, np.int64), np.empty(0)
    codes = [EXPERTS.get(e, kernel.FORMULA) for e in equations]
    programs = [empty if e in EXPERTS else (parse(e).ops, parse(e).vals) for e in equations]
    sizes = np.array([len(o) for o, _ in programs], np.int64)
    width = max(1, sizes.max())
    ops, vals = np.zeros((len(codes), width), np.int64), np.zeros((len(codes), width))
    for i, (o, v) in enumerate(programs):
        ops[i, :len(o)], vals[i, :len(v)] = o, v
    return np.array(codes, np.int64), ops, vals, sizes


def run(problems, equations, weights, fifo=False, rounded=False, limit=C.EXPANSION_LIMIT,
        jobs=4, progress=None):
    """weights are in hundredths."""
    codes, ops, vals, sizes = compile_methods(equations)
    hundredths = np.array(weights, np.int64)
    shape = len(problems), len(codes), len(hundredths)
    outcome, expanded, cost = (np.empty(shape, t) for t in (np.int8, np.int32, np.int32))
    local = threading.local()

    def one(i):
        p = problems[i]
        if not hasattr(local, "ws"):
            local.bits, local.ws = 16, kernel.workspace(16)
        total, done = shape[1]*shape[2], 0
        while done < total:
            done = kernel.grid_search(p.array, p.key, codes, ops, vals, sizes, hundredths, fifo,
                                      rounded, limit, done, local.ws, outcome[i], expanded[i],
                                      cost[i])
            if done < total:
                local.bits += 1
                local.ws = kernel.workspace(local.bits)

    with ThreadPoolExecutor(jobs) as pool:
        for n, _ in enumerate(pool.map(one, range(len(problems))), 1):
            if progress and n % 250 == 0:
                print(f"{progress}: {n}/{len(problems)}", flush=True)
    distance = np.array([p.distance for p in problems])
    return Runs(*(np.moveaxis(a, 0, -1) for a in (outcome, expanded, cost)), distance)


def solve(problem, equation, weight, fifo=False, rounded=False, limit=C.EXPANSION_LIMIT):
    """One search with its path as state keys. Returns outcome, expansions, path."""
    codes, ops, vals, _ = compile_methods([equation])
    bits = 16
    while True:
        ws = kernel.workspace(bits)
        ws.counts[kernel.METHOD] = 1
        outcome, expanded, _, entry = kernel.astar(problem.array, problem.key, codes[0], ops[0],
                                                   vals[0], weight/100, fifo, rounded, limit, ws)
        if outcome != kernel.GROW:
            break
        bits += 1
    path = []
    while entry >= 0:
        path.append(int(ws.node_key[ws.entry_node[entry]]))
        entry = ws.entry_parent[entry]
    return outcome, expanded, path[::-1]
