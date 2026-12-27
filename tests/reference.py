"""Slow, plain Python counterparts. They share no code with the kernel."""
from heapq import heappop, heappush
from itertools import count
import math

from heurishift2.puzzle import Board, Vehicle

N = 6


def make_board(cars):
    return Board(N, [Vehicle("HV"[a], lane, length) for a, lane, length in cars])


def layout(board, key):
    pos, grid = board.decode(key), {}
    for i, (car, p) in enumerate(zip(board.cars, pos)):
        for c in car.cells(N, p):
            grid[c] = i
    return pos, grid


def line(car):
    return [car.lane*N+x if car.axis == "H" else x*N+car.lane for x in range(N)]


def features(board, key):
    """Inputs as defined in the first study's sr_features.py and heuristics.py."""
    pos, grid = layout(board, key)
    corridor = line(board.cars[0])[pos[0]+2:]
    direct = {grid[c] for c in corridor if c in grid}
    move = 0
    for i in direct:
        car, p = board.cars[i], pos[i]
        if car.axis == "V":
            ends = [q for q in (2-car.length, 3) if 0 <= q <= N-car.length]
            move += min((abs(q-p) for q in ends), default=0)
        elif pos[0]+2-car.length >= 0:
            move += max(0, p-(pos[0]+2-car.length))
    seen, todo = set(direct), list(direct)
    while todo:
        i = todo.pop()
        for x in (pos[i]-1, pos[i]+board.cars[i].length):
            j = grid.get(line(board.cars[i])[x], 0) if 0 <= x < N else 0
            if j and j not in seen:
                seen.add(j)
                todo.append(j)
    return [4-pos[0], len(direct), len(seen)-len(direct), move,
            sum(c.axis == "V" for c in board.cars)]


def astar(board, start, h, w, fifo=False):
    """Returns expansions and path. h(key) must be 0 at goals."""
    serial, best = count(), {start: 0}
    heap = [(w*h(start), 0 if fifo else h(start), next(serial), 0, start, None)]
    expanded = 0
    while heap:
        _, _, _, g, key, trace = heappop(heap)
        if g != best[key]:
            continue
        if board.goal(key):
            path = [key]
            while trace:
                path.append(trace[0])
                trace = trace[1]
            return expanded, path[::-1]
        expanded += 1
        for k in board.neighbors(key):
            if g+1 < best.get(k, math.inf):
                best[k] = g+1
                v = h(k)
                heappush(heap, (g+1+w*v, 0 if fifo else v, next(serial), g+1, k, (key, trace)))
    raise AssertionError("no goal")
