"""Unit-cost search. Accept a callable h(key), never a distance table."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import inf
from time import perf_counter_ns


@dataclass
class Result:
    path: tuple = ()
    expanded: int = 0
    calls: int = 0
    eval_ns: int = 0
    total_ns: int = 0
    iterations: int = 0


def solve(board, start, heuristic, algorithm):
    begin = perf_counter_ns()
    result = Result()

    def h(k):
        t = perf_counter_ns()
        value = heuristic(k)
        result.eval_ns += perf_counter_ns()-t
        result.calls += 1
        return value

    if algorithm=="IDA*":
        iterative(board,start,h,result)
    elif algorithm in ("GBFS","A*"):
        best_first(board,start,h,result,algorithm=="A*")
    else:
        raise ValueError(algorithm)
    result.total_ns = perf_counter_ns()-begin
    return result


def best_first(board,start,h,result,astar):
    serial = count()
    best = {start:0}
    heap = [(h(start),next(serial),0,start,None)]
    result.iterations = 1
    while heap:
        _,_,g,k,prev = heappop(heap)
        if g!=best[k]:
            continue
        if board.goal(k):
            route = [k]
            while prev is not None:
                p,prev = prev
                route.append(p)
            result.path = tuple(reversed(route))
            return
        result.expanded += 1
        trace = (k,prev)
        for j in board.neighbors(k):
            cost = g+1
            if cost<best.get(j,inf):
                best[j] = cost
                priority = h(j)+(cost if astar else 0)
                heappush(heap,(priority,next(serial),cost,j,trace))


def iterative(board,start,h,result):
    """IDA* with a best-g transposition table reset on each threshold increase."""
    initial = h(start)
    limit = initial
    path = [start]

    def visit(k,g,score):
        if score>limit:
            return score
        if board.goal(k):
            result.path = tuple(path)
            return -1
        result.expanded += 1
        next_bound = inf
        for j in board.neighbors(k):
            cost = g+1
            if cost>=best.get(j,inf):
                continue
            best[j] = cost
            path.append(j)
            value = visit(j,cost,cost+h(j))
            path.pop()
            if value==-1:
                return -1
            if value<next_bound:
                next_bound = value
        return next_bound

    while limit<inf:
        result.iterations += 1
        best = {start:0}
        bound = visit(start,0,initial)
        best.clear()
        if bound==-1:
            return
        limit = bound
