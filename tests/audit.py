"""Recompute a finished run from its files:  python tests/audit.py results/plan2/main

Uses plain Python searches, the first study's own H4 and section 2-5 rules written again from
the plan. Nothing is imported from the package except the first study's Board (puzzle.py)."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT/"tests")]
import reference                                            # noqa: E402

GRID = [round(.1+.05*i, 2) for i in range(19)]+[1.25, 1.5, 1.75, 2.]
NAMES = dict(sqrtabs=lambda v: math.sqrt(abs(v)), logabs1=lambda v: math.log1p(abs(v)), abs=abs,
             square=lambda v: v*v, min=min, max=max)


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def expert():
    """H4 of the pinned first study, loaded from its own file."""
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("volume1_heuristics", ROOT/"external/HeuriShift/heuristics.py")
    sys.path.insert(0, str(ROOT/"external/HeuriShift"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Heuristics


def solve(task):
    """(problem row, equation, weights) -> [(expansions, cost)] with h computed once a state"""
    p, equation, weights = task
    board, memo = reference.make_board(json.loads(p["cars"])), {}
    code = None if equation in ("H2", "H4", "0") else compile(equation, "formula", "eval")
    h4 = expert()(board).H4 if equation == "H4" else None

    def h(key):
        if key not in memo:
            if board.goal(key) or equation == "0":
                memo[key] = 0.
            elif h4:
                memo[key] = float(h4(key))
            else:
                x = reference.features(board, key)
                memo[key] = 1.+x[1] if equation == "H2" else max(0., float(eval(
                    code, {"__builtins__": {}}, NAMES | {f"x{i}": v for i, v in enumerate(x)})))
        return memo[key]
    out = []
    for w in weights:
        expanded, path = reference.astar(board, int(p["key"]), h, w)
        out.append((expanded, len(path)-1))
    return out


def limit(n):
    """Largest k with a one-sided 97.5 % Clopper-Pearson bound of at least 99 %."""
    k = -1
    while binom.cdf(k+1, n, .01) <= .025:                   # exact test of a 1 % failure rate
        k += 1
    return k


def answer(sr_ok, linear_ok, low, high):
    """The tables of section 2."""
    if not linear_ok:
        return "유보", "비교 기준이 없으므로"
    if not sr_ok:
        return "입증되지 않음", "보이지 못했으므로"
    if high <= .9:
        return "예", "10% 이상 줄였다"
    if low <= .9:
        return "유보", "가릴 수 없다"
    e = 1/.9
    return "아니요", ("선형식의 확장 수가 10% 이상 적었다" if low >= e else
                   "10% 이상인지는 불확실" if low > 1 and high >= e else
                   "선형식의 확장 수가 더 적었지만" if low > 1 else
                   "우열은 불확실" if high >= 1 else "SR의 확장 수가 더 적었지만")


def pick(members, rows, logs, fails, allowed):
    """Section 5, rules 1-3. logs[c] and fails[c] are indexed [w][problem]."""
    best = {}
    for c in members:
        ok = [(sum(logs[c][k])/len(logs[c][k]), k) for k in range(len(GRID))
              if sum(fails[c][k]) <= allowed]
        if ok:
            best[c] = min(ok)
    leader = min(best, key=lambda c: (best[c][0], c))
    near = []
    for c, (score, k) in best.items():
        d = [a-b for a, b in zip(logs[c][k], logs[leader][best[leader][1]])]
        mean = sum(d)/len(d)
        se = math.sqrt(sum((v-mean)**2 for v in d)/(len(d)-1)/len(d))
        if mean <= se:
            near.append((int(rows[c]["complexity"]), score, c))
    c = min(near)[2]
    return c, best[c][1]


def main(folder, jobs=2):
    folder, checks = Path(folder), []

    def check(text, ok):
        checks.append(ok)
        print("통과" if ok else "불일치", "·", text, flush=True)

    model = json.loads((folder/"model.json").read_text(encoding="utf-8"))["methods"]
    verdict = json.loads((folder/"verdict.json").read_text(encoding="utf-8"))
    chosen = json.loads((folder/"selected.json").read_text(encoding="utf-8"))
    quality = json.loads((folder/"quality.json").read_text(encoding="utf-8"))
    groups = json.loads((folder/"groups.json").read_text(encoding="utf-8"))
    rows, runs = table(folder/"candidates.csv"), table(folder/"final_runs.csv")
    problems = {s: table(folder/f"problems_{s}.csv") for s in ("select", "quality", "final")}
    training = table(folder.parent/"training/problems.csv")
    ids = [(p["cars"], p["min_key"]) for s in (*problems.values(), training) for p in s]
    check("학습 자료와 분할 사이에 같은 성분이 없다", len(ids) == len(set(ids)))
    with ProcessPoolExecutor(jobs) as pool:
        table_of = lambda ps, equation, weights: list(pool.map(
            solve, [(p, equation, weights) for p in ps], chunksize=20))     # [problem][weight]
        many = lambda ps, equation, w: [row[0] for row in table_of(ps, equation, [w])]
        # Shortest distances and all four main-table methods on the final problems
        final = problems["final"]
        check("최종 문제의 최단거리", [c for _, c in many(final[:300], "0", 0.)]
              == [int(p["distance"]) for p in final[:300]])
        got = {}
        for name in ("SR", "LIN", "H2", "H4"):
            m = model[name]
            got[name] = many(final, m["equation"], m["weight"]/100)
            check(f"최종 문제에서 {name}의 확장 수와 해 길이", got[name] == [
                (int(r[f"{name}_expanded"]), int(r[f"{name}_cost"])) for r in runs])
        # Section 2 from these independent searches
        n, best = len(final), [int(p["distance"]) for p in final]
        k = verdict["failure_limit"]
        check(f"품질 한계 {k}건 ({n:,}문제)", k == limit(n) or (k, n) == (62, 8000))
        ok = {m: model[m]["quality_passed"]
              and sum(c != d for (_, c), d in zip(got[m], best)) <= k for m in ("SR", "LIN")}
        ratio = np.array([math.log(a/b) for (a, _), (b, _) in zip(got["SR"], got["LIN"])])
        rng = np.random.default_rng(9100005)
        means = np.sort([ratio[rng.integers(n, size=n)].mean() for _ in range(20000)])
        r, low, high = (float(np.exp(v)) for v in
                        (ratio.mean(), *np.percentile(means, [2.5, 97.5])))
        check(f"R = {r:.4f}, 95% 구간 {low:.4f}~{high:.4f}",
              np.allclose([r, low, high], [verdict["R"], *verdict["ci95"]], rtol=1e-9))
        half = 1.96*ratio.std(ddof=1)/math.sqrt(n)
        check("정규근사 구간과 비슷하다", abs(math.log(low)-(ratio.mean()-half)) < .15*half
              and abs(math.log(high)-(ratio.mean()+half)) < .15*half)
        word, words = answer(ok["SR"], ok["LIN"], low, high)
        check(f"판정 '{word}'", verdict["answer"] == word and words in verdict["conclusion"])
        # Selection of the main pair: a random part of the table again, then the rules
        select, size = problems["select"], len(problems["select"])
        allowed = size*6//2000
        curve = {(int(r["candidate"]), float(r["w"])): r for r in table(folder/"w_curve.csv")}
        random.seed(1)
        cells = random.sample([c for c in curve if c[0] < len(rows)], 40)
        same = True
        for cell in cells:
            part = many(select, rows[cell[0]]["equation"], cell[1])
            mean = math.exp(sum(math.log(e) for e, _ in part)/size)
            wrong = sum(c != int(p["distance"]) for (_, c), p in zip(part, select))
            same &= (abs(mean/float(curve[cell]["geomean_expanded"])-1) < 2e-4
                     and wrong == int(curve[cell]["failures"]))
        check(f"선택 표에서 무작위로 고른 {len(cells)}칸 ({len(cells)*size:,}회 탐색)", same)
        for name in ("SR", "LIN"):
            # Only candidates within 25 % of the leader can matter for the 1-SE rule.
            score = {}
            for c in groups[name]:
                ok_w = [float(curve[c, w]["geomean_expanded"]) for w in GRID
                        if int(curve[c, w]["failures"]) <= allowed]
                if ok_w:
                    score[c] = min(ok_w)
            close = [c for c in score if score[c] <= 1.25*min(score.values())]
            logs, fails = defaultdict(lambda: [[9.]*size]*len(GRID)), \
                defaultdict(lambda: [[1]*size]*len(GRID))
            for c in close:
                k = min((float(curve[c, w]["geomean_expanded"]), i) for i, w in enumerate(GRID)
                        if int(curve[c, w]["failures"]) <= allowed)[1]
                part = many(select, rows[c]["equation"], GRID[k])
                logs[c], fails[c] = list(logs[c]), list(fails[c])
                logs[c][k] = [math.log(e) for e, _ in part]
                fails[c][k] = [s != int(p["distance"]) for (_, s), p in zip(part, select)]
            c, k = pick(close, rows, logs, fails, allowed)
            s = chosen["groups"][name]
            check(f"{name}: 5절 규칙으로 고른 수식과 w {GRID[k]}",
                  (rows[c]["equation"], round(GRID[k]*100)) == (s["equation"], s["grid_weight"]))
            lo, hi = GRID[max(k-1, 0)], GRID[min(k+1, len(GRID)-1)]
            fine, steps = [], list(range(round(lo*100), round(hi*100)+1))
            for v, part in zip(steps, zip(*table_of(select, s["equation"],
                                                    [v/100 for v in steps]))):
                if sum(c != int(p["distance"]) for (_, c), p in zip(part, select)) <= allowed:
                    fine.append((sum(math.log(e) for e, _ in part)/size, v))
            score, v = min(fine)
            tied = [u for t, u in fine if abs(t-score) < 1e-12]
            check(f"{name}: 0.01 간격 재탐색 w {min(tied)/100}", min(tied) == s["weight"])
            w, tries = s["weight"], 0
            while sum(c != int(p["distance"]) for (_, c), p in zip(
                    many(problems["quality"], s["equation"], w/100), problems["quality"])) > quality["limit"] and tries < 3:
                w, tries = w-5, tries+1
            check(f"{name}: 품질 확인 뒤 w {w/100}", w == model[name]["weight"])
    print(f"{sum(checks)}/{len(checks)} 항목 일치")
    return all(checks)


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], *map(int, sys.argv[2:3])))
