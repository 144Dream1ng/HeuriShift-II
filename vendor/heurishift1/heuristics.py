"""H0-H4 for solvable Rush Hour components under the slide-cost rule."""

NAMES = ("H0","H1","H2","H3","H4")


class Heuristics:
    def __init__(self, board):
        self.b = board
        n = board.n
        self.n = n
        self.exit_row = board.cars[0].lane
        self.lines = [tuple(car.lane*n+i if car.axis=="H" else i*n+car.lane
                            for i in range(n)) for car in board.cars]
        self.lengths = [c.length for c in board.cars]
        self.corridors = [sum(1 << j for j in self.lines[0][p+2:]) for p in range(n-1)]

    def H0(self, key):
        return 0

    def H1(self, key):
        return self.n-2-key%(self.n-1)

    def H2(self, key):
        path = self.corridors[key%(self.n-1)]
        if not path:
            return 0
        count = 1
        for i in range(1,len(self.b.cars)):
            p = key//self.b.weights[i]%self.b.bases[i]
            if self.b.masks[i][p] & path:
                count += 1
        return count

    def layout(self, key):
        pos = self.b.decode(key)
        grid = [-1]*(self.n*self.n)
        for i,x in enumerate(pos):
            for cell in self.lines[i][x:x+self.lengths[i]]:
                grid[cell] = i
        direct = [grid[j] for j in self.lines[0][pos[0]+2:] if grid[j]>0]
        return pos,grid,direct

    def H3(self, key):
        if self.b.goal(key):
            return 0
        pos,grid,todo = self.layout(key)
        seen = set(todo)
        while todo:
            i = todo.pop()
            for x in (pos[i]-1, pos[i]+self.lengths[i]):
                if 0<=x<self.n:
                    j = grid[self.lines[i][x]]
                    if j>0 and j not in seen:
                        seen.add(j)
                        todo.append(j)
        return len(seen)

    def H4(self, key):
        if self.b.goal(key):
            return 0
        pos,grid,direct = self.layout(key)
        if not direct:
            return 1

        def clear(i, forbidden, seen):
            # Choose locally, preserving the counted set from earlier blockers.
            if i in seen:
                return seen
            base = seen | {i}
            line, start, length = self.lines[i], pos[i], self.lengths[i]
            stop = start+length
            hits = [x for x in range(self.n) if line[x] in forbidden]
            best = None
            for dest in (hits[0]-length, hits[-1]+1):
                if dest<0 or dest+length>self.n:
                    continue
                swept = (line[dest:start][::-1] if dest<start else line[stop:dest+length])
                choice = base
                for cell in swept:
                    j = grid[cell]
                    if j>0 and j not in choice:
                        choice = clear(j, swept, choice)
                if best is None or len(choice)<len(best):
                    best = choice
                if len(best)==len(base):
                    break
            # If neither direction fits, count only i; never infer an unsolvable board.
            return best if best is not None else base

        counted = {0}
        for i in direct:
            counted = clear(i,self.lines[0][pos[0]+2:],counted)
        return len(counted)
