"""The first vehicle is the target. Other vehicles cannot pass each other in a lane."""
from dataclasses import dataclass
from math import prod
from random import Random


@dataclass(frozen=True, order=True)
class Vehicle:
    axis: str
    lane: int
    length: int

    def cells(self, n, start):
        for x in range(start, start + self.length):
            yield self.lane * n + x if self.axis == "H" else x * n + self.lane


class Board:
    def __init__(self, n, vehicles):
        self.n, self.cars = n, tuple(vehicles)
        if self.cars[0] != Vehicle("H", (n-1)//2, 2):
            raise ValueError("target must be first on the exit row")
        self.bases = [n - car.length + 1 for car in self.cars]
        self.size = prod(self.bases)
        self.weights = [prod(self.bases[:i]) for i in range(len(self.cars))]
        self.masks = [[sum(1 << cell for cell in car.cells(n, p))
                       for p in range(base)] for car, base in zip(self.cars, self.bases)]

    def encode(self, positions):
        if len(positions) != len(self.cars) or any(
                not 0 <= x < b for x, b in zip(positions, self.bases)):
            raise ValueError("invalid position")
        return sum(x*w for x, w in zip(positions, self.weights))

    def decode(self, key):
        if not 0 <= key < self.size:
            raise ValueError("invalid key")
        return tuple(key // w % b for w, b in zip(self.weights, self.bases))

    def goal(self, key):
        return key % self.bases[0] == self.n - 2

    def neighbors(self, key):
        pos = self.decode(key)
        full = 0
        for masks, p in zip(self.masks, pos):
            full |= masks[p]
        for masks, p, weight in zip(self.masks, pos, self.weights):
            rest = full ^ masks[p]
            for step in (-1, 1):
                q = p + step
                while 0 <= q < len(masks) and not rest & masks[q]:
                    yield key + (q-p)*weight
                    q += step

    def render(self, key):
        grid = ["."] * self.n**2
        for i, (car, x) in enumerate(zip(self.cars, self.decode(key))):
            for cell in car.cells(self.n, x):
                if grid[cell] != ".":
                    raise ValueError("overlap")
                grid[cell] = "RABCDEFGHIJKLMNOPQSTUVWXYZ"[i]
        return ["".join(grid[j:j+self.n]) for j in range(0, len(grid), self.n)]


def canonical(n, pieces):
    # Within each lane the order is invariant, even for cars of different lengths.
    order = [pieces[0], *sorted(pieces[1:], key=lambda v: (v[0], v[1], v[3]))]
    board = Board(n, [Vehicle(a, lane, length) for a, lane, length, p in order])
    return board, board.encode([p for a, lane, length, p in order])


def generate(seed, n=5, lengths=(3, 3, 2, 2, 2)):
    rng = Random(seed)
    target = ("H", (n-1)//2, 2, n-2)
    for attempt in range(1, 1001):
        pieces = [target]
        occupied = set(Vehicle(*target[:3]).cells(n, target[3]))
        for length in lengths:
            options = []
            for axis in ("H", "V"):
                for lane in range(n):
                    car = Vehicle(axis, lane, length)
                    for p in range(n-length+1):
                        cells = set(car.cells(n, p))
                        if cells.isdisjoint(occupied):
                            options.append(((axis, lane, length, p), cells))
            if not options:
                break
            piece, cells = rng.choice(options)
            pieces.append(piece)
            occupied.update(cells)
        else:
            return *canonical(n, pieces), attempt
    raise RuntimeError("no valid start after 1000 attempts")
