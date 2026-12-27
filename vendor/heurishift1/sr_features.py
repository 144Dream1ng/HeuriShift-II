"""State features for Rush Hour boards."""

import numpy as np

from heuristics import Heuristics
from puzzle import Board


def _coords(car, pos):
    if car.axis == "H":
        return pos, car.lane
    return car.lane, pos


def features(board: Board, key: int) -> np.ndarray:
    pos = board.decode(key)
    ordered = [0] + sorted(range(1, len(board.cars)),
                            key=lambda i: (_coords(board.cars[i], pos[i])[1],
                                          _coords(board.cars[i], pos[i])[0]))
    h = Heuristics(board)
    layout_pos, grid, direct = h.layout(key)
    distinct_direct = len(set(direct))
    h1 = float(h.H1(key))
    h3 = float(h.H3(key))
    target_pos = pos[0]
    n = board.n
    exit_row = board.cars[0].lane

    # Minimum geometric displacement to clear the target corridor.
    A = target_pos + 2
    disp_sum = 0.0
    for i in set(direct):
        car = board.cars[i]
        p = pos[i]
        L = car.length
        if car.axis == "V":
            r = exit_row
            cands = []
            qu = r - L
            if 0 <= qu <= n - L:
                cands.append(abs(qu - p))
            qd = r + 1
            if 0 <= qd <= n - L:
                cands.append(abs(qd - p))
            disp_sum += min(cands) if cands else 0.0
        else:
            # Horizontal blocker: can only move left out of the corridor.
            q = A - L
            if 0 <= q <= n - L:
                disp_sum += max(0, p - q)
            else:
                disp_sum += 0.0

    occupied = sum(1 for cell in grid if cell != -1)
    n_vert = sum(1 for c in board.cars if c.axis == "V")
    n_horiz = sum(1 for c in board.cars if c.axis == "H")

    vec = np.zeros(79, dtype=np.float32)
    slot = 0
    for idx in ordered[:18]:
        car = board.cars[idx]
        x, y = _coords(car, pos[idx])
        vec[slot] = float(x)
        vec[slot + 1] = float(y)
        vec[slot + 2] = 1.0 if car.axis == "H" else 0.0
        vec[slot + 3] = float(car.length)
        slot += 4
    vec[72] = h1
    vec[73] = float(distinct_direct)
    vec[74] = h3 - float(distinct_direct)
    vec[75] = float(disp_sum)
    vec[76] = occupied / (n * n)
    vec[77] = float(n_vert)
    vec[78] = float(n_horiz)
    return vec