"""Compiled search kernel. Every method runs through the same A* below.

A state is the mixed-radix key of puzzle.Board. Neighbours are visited in the same order as
Board.neighbors, so expansion counts match the Python solver of the first study.
"""
from collections import namedtuple

import numpy as np
from numba import njit

N = 6
OPTS = dict(nogil=True, cache=True, error_model="numpy")

FORMULA, H2, H4 = 0, 2, 4                                   # method codes
SOLVED, LIMIT, NONFINITE, EXHAUSTED, GROW = range(5)        # search outcomes
CONST, VAR, ADD, SUB, MUL, DIV, MIN, MAX, ABS, SQUARE, SQRTABS, LOGABS1 = range(12)

Workspace = namedtuple("Workspace", "counts table node_key node_home node_x ready node_h h_owner "
                                    "node_g g_owner succ_at succ_n succ "
                                    "entry_node entry_g entry_parent heap_f heap_h heap_s")
NODES, SUCC, SEARCH, METHOD = range(4)                      # Workspace.counts


def workspace(bits=16):
    """Room for 2**(bits-1) states. The upper part caches one problem's state graph; the g
    values and the queue belong to a single search and are invalidated by owner stamps."""
    size, half = 1 << bits, 1 << (bits-1)
    small = lambda n: np.empty(n, np.int32)
    return Workspace(np.zeros(4, np.int64), np.full(size, -1, np.int32),
                     np.empty(half, np.int64), small(half), np.empty((half, 5)),
                     np.empty(half, np.bool_), np.empty(half), np.zeros(half, np.int32),
                     small(half), np.zeros(half, np.int32), small(half), small(half),
                     small(8*size), small(2*size), small(2*size), small(2*size),
                     np.empty(2*size), np.empty(2*size), small(2*size))


@njit(**OPTS)
def cell(axis, lane, x):
    return x*N+lane if axis else lane*N+x


@njit(**OPTS)
def geometry(cars):
    v = len(cars)
    bases, weights = np.empty(v, np.int64), np.empty(v, np.int64)
    masks = np.zeros((v, N), np.int64)
    w = 1
    for i in range(v):
        axis, lane, length = cars[i]
        bases[i] = N-length+1
        weights[i] = w
        w *= bases[i]
        for p in range(bases[i]):
            for x in range(p, p+length):
                masks[i, p] |= 1 << cell(axis, lane, x)
    return bases, weights, masks


@njit(**OPTS)
def decode(key, bases, pos):
    for i in range(len(bases)):
        pos[i] = key % bases[i]
        key //= bases[i]


@njit(**OPTS)
def popcount(x):
    n = 0
    while x:
        x &= x-1
        n += 1
    return n


@njit(**OPTS)
def fill(cars, pos, grid):
    grid[:] = -1
    for i in range(len(cars)):
        axis, lane, length = cars[i]
        for x in range(pos[i], pos[i]+length):
            grid[cell(axis, lane, x)] = i


@njit(**OPTS)
def blockers(cars, pos, grid):
    """Bit set of the vehicles between the target and the exit."""
    direct = 0
    for x in range(pos[0]+2, N):
        j = grid[cars[0, 1]*N+x]
        if j > 0:
            direct |= 1 << j
    return direct


@njit(**OPTS)
def features(cars, pos, grid, x):
    """The five inputs of section 4, in config.FEATURES order. The grid must be filled."""
    row, target = cars[0, 1], pos[0]
    direct = blockers(cars, pos, grid)
    displacement = 0
    for i in range(1, len(cars)):
        if not direct >> i & 1:
            continue
        axis, lane, length = cars[i]
        if axis:
            up, down = row-length, row+1
            best = N
            if up >= 0:
                best = min(best, abs(up-pos[i]))
            if down+length <= N:
                best = min(best, abs(down-pos[i]))
            displacement += best if best < N else 0
        elif target+2-length >= 0:
            displacement += max(0, pos[i]-(target+2-length))
    seen = todo = direct
    while todo:
        i = popcount((todo & -todo)-1)
        todo &= todo-1
        axis, lane, length = cars[i]
        for e in (pos[i]-1, pos[i]+length):
            if 0 <= e < N:
                j = grid[cell(axis, lane, e)]
                if j > 0 and not seen >> j & 1:
                    seen |= 1 << j
                    todo |= 1 << j
    count = popcount(direct)
    x[0] = N-2-target
    x[1] = count
    x[2] = popcount(seen)-count
    x[3] = displacement
    x[4] = cars[:, 0].sum()


@njit("int64(int64,int64,int64,int64[:,::1],int64[::1],int64[::1])", **OPTS)
def clear(i, forbidden, seen, cars, pos, grid):
    """H4 recursion of the first study: vehicles counted once i has left the forbidden cells."""
    if seen >> i & 1:
        return seen
    base = seen | 1 << i
    axis, lane, length = cars[i]
    start, first, last = pos[i], -1, -1
    for x in range(N):
        if forbidden >> cell(axis, lane, x) & 1:
            if first < 0:
                first = x
            last = x
    best = -1
    for dest in (first-length, last+1):
        if dest < 0 or dest+length > N:
            continue
        if dest < start:
            a, b, step = start-1, dest-1, -1
        else:
            a, b, step = start+length, dest+length, 1
        swept = 0
        for x in range(a, b, step):
            swept |= 1 << cell(axis, lane, x)
        choice = base
        for x in range(a, b, step):
            j = grid[cell(axis, lane, x)]
            if j > 0 and not choice >> j & 1:
                choice = clear(j, swept, choice, cars, pos, grid)
        if best < 0 or popcount(choice) < popcount(best):
            best = choice
        if popcount(best) == popcount(base):
            break
    return best if best >= 0 else base


@njit(**OPTS)
def h4(cars, pos, grid):
    row, corridor = cars[0, 1], 0
    for x in range(pos[0]+2, N):
        corridor |= 1 << (row*N+x)
    counted = 1
    for x in range(pos[0]+2, N):
        j = grid[row*N+x]
        if j > 0:
            counted = clear(j, corridor, counted, cars, pos, grid)
    return popcount(counted)


@njit(**OPTS)
def evaluate(ops, vals, x, stack):
    """Postfix program. min and max propagate NaN, as in Julia."""
    n = 0
    for t in range(len(ops)):
        op = ops[t]
        if op == CONST:
            stack[n] = vals[t]
            n += 1
        elif op == VAR:
            stack[n] = x[int(vals[t])]
            n += 1
        elif op <= MAX:
            n -= 1
            a, b = stack[n-1], stack[n]
            if op == ADD:
                a += b
            elif op == SUB:
                a -= b
            elif op == MUL:
                a *= b
            elif op == DIV:
                a /= b
            elif a != a or b != b:
                a = np.nan
            elif op == MIN:
                a = min(a, b)
            else:
                a = max(a, b)
            stack[n-1] = a
        else:
            a = stack[n-1]
            if op == ABS:
                a = abs(a)
            elif op == SQUARE:
                a = a*a
            elif op == SQRTABS:
                a = np.sqrt(abs(a))
            else:
                a = np.log1p(abs(a))
            stack[n-1] = a
    return stack[0]


@njit(**OPTS)
def predict(ops, vals, rows):
    """Raw formula output for a feature matrix. No clipping."""
    out, stack = np.empty(len(rows)), np.empty(len(ops)+1)
    for r in range(len(rows)):
        out[r] = evaluate(ops, vals, rows[r], stack)
    return out


@njit(**OPTS)
def heuristic(ws, node, method, ops, vals, rounded, cars, bases, pos, grid, stack):
    """Compute and cache h of a state. NaN marks a non-finite output."""
    key = ws.node_key[node]
    if key % bases[0] == N-2:
        h = 0.
    else:
        if method != FORMULA or not ws.ready[node]:
            decode(key, bases, pos)
            fill(cars, pos, grid)
        if method == H2:
            h = 1.+popcount(blockers(cars, pos, grid))
        elif method == H4:
            h = float(h4(cars, pos, grid))
        else:
            if not ws.ready[node]:
                features(cars, pos, grid, ws.node_x[node])
                ws.ready[node] = True
            h = evaluate(ops, vals, ws.node_x[node], stack)
            h = max(0., h) if np.isfinite(h) else np.nan
            if rounded:
                h = np.floor(h+.5)
    ws.node_h[node], ws.h_owner[node] = h, ws.counts[METHOD]
    return h


# The heap keeps (f, h, serial) in three arrays. Serials are unique, so the order is total.

@njit(**OPTS)
def push(fs, hs, serials, size, f, h, serial):
    i = size
    while i:
        up = (i-1) >> 1
        if fs[up] < f or fs[up] == f and hs[up] <= h:       # an older serial wins the last tie
            break
        fs[i], hs[i], serials[i] = fs[up], hs[up], serials[up]
        i = up
    fs[i], hs[i], serials[i] = f, h, serial


@njit(**OPTS)
def pop(fs, hs, serials, size):
    """Remove the minimum of a heap with the given size and return its serial."""
    top, size = serials[0], size-1
    f, h, serial = fs[size], hs[size], serials[size]
    i = 0
    while True:
        c = 2*i+1
        if c >= size:
            break
        d = c+1
        if d < size and (fs[d] < fs[c] or fs[d] == fs[c] and (
                hs[d] < hs[c] or hs[d] == hs[c] and serials[d] < serials[c])):
            c = d
        if f < fs[c] or f == fs[c] and (h < hs[c] or h == hs[c] and serial < serials[c]):
            break
        fs[i], hs[i], serials[i] = fs[c], hs[c], serials[c]
        i = c
    fs[i], hs[i], serials[i] = f, h, serial
    return top


@njit(**OPTS)
def locate(table, node_key, key):
    """Hash cell that holds the key or is free for it."""
    mask = len(table)-1
    c = (key*-7046029254386353131 >> 24) & mask
    while table[c] >= 0 and node_key[table[c]] != key:
        c = (c+1) & mask
    return c


@njit(**OPTS)
def reset(ws):
    """Forget the cached problem."""
    for j in range(ws.counts[NODES]):
        ws.table[ws.node_home[j]] = -1
    ws.counts[NODES] = ws.counts[SUCC] = 0


@njit(**OPTS)
def lookup(ws, key):
    c = locate(ws.table, ws.node_key, key)
    j = ws.table[c]
    if j < 0:
        j = ws.counts[NODES]
        ws.counts[NODES] += 1
        ws.table[c] = j
        ws.node_key[j], ws.node_home[j] = key, c
        ws.ready[j], ws.succ_at[j] = False, -1
        ws.h_owner[j] = ws.g_owner[j] = 0
    return j


@njit(**OPTS)
def successors(ws, node, bases, weights, masks, pos):
    """Cache the moves of a state, in Board.neighbors order."""
    key, at = ws.node_key[node], ws.counts[SUCC]
    decode(key, bases, pos)
    full = 0
    for i in range(len(bases)):
        full |= masks[i, pos[i]]
    for i in range(len(bases)):
        rest = full ^ masks[i, pos[i]]
        for step in (-1, 1):
            q = pos[i]+step
            while 0 <= q < bases[i] and not rest & masks[i, q]:
                ws.succ[ws.counts[SUCC]] = lookup(ws, key+(q-pos[i])*weights[i])
                ws.counts[SUCC] += 1
                q += step
    ws.succ_at[node], ws.succ_n[node] = at, ws.counts[SUCC]-at


@njit(**OPTS)
def astar(cars, start, method, ops, vals, w, fifo, rounded, limit, ws):
    """Priority (g+w*h, h, insertion). Reopens states. Returns outcome, expansions, g, entry.

    Call reset(ws) before a new problem and raise counts[METHOD] before a new heuristic."""
    bases, weights, masks = geometry(cars)
    most = len(cars)*N                  # more than any state's number of moves
    pos, grid, stack = np.empty(len(cars), np.int64), np.empty(N*N, np.int64), np.empty(len(ops)+1)
    # Local names: passing or indexing the whole workspace in the inner loop is slow.
    node_key, node_h, h_owner, node_g, g_owner = (ws.node_key, ws.node_h, ws.h_owner, ws.node_g,
                                                  ws.g_owner)
    succ_at, succ_n, succ, counts = ws.succ_at, ws.succ_n, ws.succ, ws.counts
    entry_node, entry_g, entry_parent = ws.entry_node, ws.entry_g, ws.entry_parent
    fs, hs, serials = ws.heap_f, ws.heap_h, ws.heap_s
    counts[SEARCH] += 1
    search, current = counts[SEARCH], counts[METHOD]
    root = lookup(ws, start)
    h = heuristic(ws, root, method, ops, vals, rounded, cars, bases, pos, grid, stack)
    if h != h:
        return NONFINITE, 0, -1, -1
    node_g[root], g_owner[root] = 0, search
    entry_node[0], entry_g[0], entry_parent[0] = root, 0, -1
    push(fs, hs, serials, 0, w*h, 0. if fifo else h, 0)
    entries = size = 1
    expanded = 0
    while size:
        entry = pop(fs, hs, serials, size)
        size -= 1
        g, node = entry_g[entry], entry_node[entry]
        if g != node_g[node]:
            continue
        if node_key[node] % bases[0] == N-2:
            return SOLVED, expanded, g, entry
        if expanded == limit:
            return LIMIT, expanded, -1, -1
        if entries+most > len(entry_node):
            return GROW, 0, -1, -1
        if succ_at[node] < 0:
            if counts[NODES]+most > len(node_key) or counts[SUCC]+most > len(succ):
                return GROW, 0, -1, -1
            successors(ws, node, bases, weights, masks, pos)
        expanded += 1
        for t in range(succ_at[node], succ_at[node]+succ_n[node]):
            j = succ[t]
            if g_owner[j] == search and g+1 >= node_g[j]:
                continue
            if h_owner[j] == current:
                h = node_h[j]
            else:
                h = heuristic(ws, j, method, ops, vals, rounded, cars, bases, pos, grid, stack)
            if h != h:
                return NONFINITE, expanded, -1, -1
            node_g[j], g_owner[j] = g+1, search
            entry_node[entries], entry_g[entries], entry_parent[entries] = j, g+1, entry
            push(fs, hs, serials, size, g+1+w*h, 0. if fifo else h, entries)
            entries += 1
            size += 1
    return EXHAUSTED, expanded, -1, -1


@njit(**OPTS)
def grid_search(cars, start, methods, ops, vals, sizes, hundredths, fifo, rounded, limit, first,
                ws, outcome, expanded, cost):
    """All formulas and weights on one problem. Returns the index to resume from after GROW."""
    reset(ws)
    total = len(methods)*len(hundredths)
    for t in range(first, total):
        m, k = t//len(hundredths), t % len(hundredths)
        if t == first or k == 0:
            ws.counts[METHOD] += 1
        n = sizes[m]
        o, e, g, _ = astar(cars, start, methods[m], ops[m, :n], vals[m, :n], hundredths[k]/100,
                           fifo, rounded, limit, ws)
        if o == GROW:
            return t
        outcome[m, k], expanded[m, k], cost[m, k] = o, e, g
    return total


@njit(**OPTS)
def repeat_search(cars, start, method, ops, vals, w, limit, ws, times):
    """For timing: every search starts from an empty cache, as a single query would."""
    outcome = expanded = 0
    for _ in range(times):
        reset(ws)
        ws.counts[METHOD] += 1
        outcome, expanded, _, _ = astar(cars, start, method, ops, vals, w, False, False, limit, ws)
    return outcome, expanded


@njit(**OPTS)
def state_features(cars, keys):
    bases, _, _ = geometry(cars)
    pos, grid = np.empty(len(cars), np.int64), np.empty(N*N, np.int64)
    out = np.empty((len(keys), 5))
    for r in range(len(keys)):
        decode(keys[r], bases, pos)
        fill(cars, pos, grid)
        features(cars, pos, grid, out[r])
    return out


@njit(**OPTS)
def expert_values(cars, keys, method):
    """H2 or H4 of unsolved states."""
    bases, _, _ = geometry(cars)
    pos, grid = np.empty(len(cars), np.int64), np.empty(N*N, np.int64)
    out = np.empty(len(keys), np.int64)
    for r in range(len(keys)):
        decode(keys[r], bases, pos)
        fill(cars, pos, grid)
        out[r] = 1+popcount(blockers(cars, pos, grid)) if method == H2 else h4(cars, pos, grid)
    return out


@njit(**OPTS)
def component(cars, start, bits):
    """Whole connected component with exact distances to the nearest goal, or empty arrays if
    2**(bits-1) states are not enough."""
    bases, weights, masks = geometry(cars)
    v, cap = len(cars), 1 << (bits-1)
    table = np.full(2*cap, -1, np.int32)
    keys, dist = np.empty(cap, np.int64), np.full(cap, -1, np.int32)
    pos, order = np.empty(v, np.int64), np.empty(cap, np.int32)
    table[locate(table, keys, start)] = 0
    keys[0] = start
    count = 1
    for pass_ in range(2):
        head, tail = 0, count
        if pass_:                       # second pass: from all goals, same undirected moves
            tail = 0
            for j in range(count):
                if keys[j] % bases[0] == N-2:
                    dist[j] = 0
                    order[tail] = j
                    tail += 1
        while head < (tail if pass_ else count):
            node = order[head] if pass_ else head
            head += 1
            key = keys[node]
            decode(key, bases, pos)
            full = 0
            for i in range(v):
                full |= masks[i, pos[i]]
            for i in range(v):
                rest = full ^ masks[i, pos[i]]
                for step in (-1, 1):
                    q = pos[i]+step
                    while 0 <= q < bases[i] and not rest & masks[i, q]:
                        k = key+(q-pos[i])*weights[i]
                        c = locate(table, keys, k)
                        j = table[c]
                        if pass_:
                            if dist[j] < 0:
                                dist[j] = dist[node]+1
                                order[tail] = j
                                tail += 1
                        elif j < 0:
                            if count == cap:
                                return keys[:0].copy(), dist[:0].copy()
                            table[c] = count
                            keys[count] = k
                            count += 1
                        q += step
    return keys[:count].copy(), dist[:count].copy()
