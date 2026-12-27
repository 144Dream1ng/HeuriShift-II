from collections import deque
from dataclasses import dataclass


@dataclass
class Stats:
    visited: int = 0
    expanded: int = 0
    queue_max: int = 0


def traverse(board, starts, universe=None):
    """Single-source discovery or multi-goal labeling without storing edges."""
    q = deque(starts)
    depths = {k: 0 for k in q}
    if not depths:
        raise ValueError("empty source set")
    peak = len(q)
    while q:
        key = q.popleft()
        for nxt in board.neighbors(key):
            if nxt not in depths:
                depths[nxt] = depths[key] + 1
                q.append(nxt)
        peak = max(peak, len(q))
    if universe is not None and (len(depths) != len(universe)
                                 or any(k not in depths for k in universe)):
        raise ValueError("reverse search missed or escaped component")
    return depths, Stats(len(depths), len(depths), peak)


def component_id(board, keys):
    return board.n, board.cars, min(keys)


class Reference:
    """Independent forward search with tuples and an explicit grid."""
    def __init__(self, board):
        self.n = board.n
        self.cars = board.cars

    def goal(self, state):
        return state[0] + 2 == self.n

    def neighbors(self, state):
        grid = [[False]*self.n for _ in range(self.n)]
        for car, pos in zip(self.cars, state):
            for k in range(car.length):
                y, x = ((car.lane, pos+k) if car.axis == "H" else (pos+k, car.lane))
                if grid[y][x]:
                    raise ValueError("invalid reference state")
                grid[y][x] = True
        for i, (car, pos) in enumerate(zip(self.cars, state)):
            for step in (-1, 1):
                edge = pos-1 if step < 0 else pos+car.length
                dest = pos
                while 0 <= edge < self.n:
                    y, x = ((car.lane, edge) if car.axis == "H" else (edge, car.lane))
                    if grid[y][x]:
                        break
                    dest += step
                    yield state[:i] + (dest,) + state[i+1:]
                    edge += step

    def solve(self, start):
        parents = {start: None}
        q = deque([start])
        stats = Stats(queue_max=1)
        while q:
            s = q.popleft()
            if self.goal(s):
                stats.visited = len(parents)
                path = []
                while s is not None:
                    path.append(s)
                    s = parents[s]
                return path[::-1], stats
            stats.expanded += 1
            for nxt in self.neighbors(s):
                if nxt not in parents:
                    parents[nxt] = s
                    q.append(nxt)
            stats.queue_max = max(stats.queue_max, len(q))
        stats.visited = len(parents)
        return [], stats


def descending_path(board, distances, key):
    result = [key]
    while distances[key]:
        key = next(n for n in board.neighbors(key) if distances[n] == distances[key]-1)
        result.append(key)
    return result
