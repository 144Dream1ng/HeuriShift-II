"""The steps of section 9. Each stage reads the files of the previous ones and writes its own."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from . import config as C
from . import data, freeze, kernel, linear, search, selection, sr, verdict
from .formula import parse
from .puzzle import Board, Vehicle

MAIN_GROUPS = ("SR", "LIN")
EXPERTS = ("H2", "H4")


@dataclass(frozen=True)
class Profile:
    """'main' follows the plan and needs the freezes; 'dryrun' uses first-study problems."""
    name: str = "main"
    sr_seeds: tuple = C.SR_SEEDS
    max_evals: int = 0                  # 0: the recorded budget decision
    jobs: int = 4                       # search threads
    sr_jobs: int = 1                    # PySR processes

    @property
    def main(self):
        return self.name == "main"

    @property
    def folder(self):
        return C.RESULTS/self.name

    def path(self, name):
        return self.folder/name

    def problems(self, split):
        return data.load_problems(self.path(f"problems_{split}.csv"))

    def create(self, name):
        """A path that must not exist yet: no stage overwrites earlier results."""
        path = self.path(name)
        if path.exists():
            raise SystemExit(f"이미 있는 결과입니다: {path.relative_to(C.ROOT)}")
        return path

    def need(self, name, stage):
        path = self.path(name)
        if not path.exists():
            raise SystemExit(f"먼저 '{stage}' 단계를 실행하세요 ({path.relative_to(C.ROOT)} 없음).")
        return path


# ---- steps before the main run ------------------------------------------------------------

def dataset(jobs):
    """Section 3: the training components and rows. The only new problems before the freeze."""
    path = C.TRAINING/"rows.npz"
    if path.exists():
        raise SystemExit(f"이미 있는 결과입니다: {path.relative_to(C.ROOT)}")
    problems, log, (x, y, ids) = data.generate_training(jobs)
    data.check_training(x, y, ids)
    file = C.TRAINING/"problems.csv"
    data.save_problems(file, problems)
    data.write_json(C.TRAINING/"generation.json", dict(
        problems=len(problems), rows=len(y), training_sha256=data.training_hash(x, y, ids),
        problems_sha256=data.text_digest(file), **log))
    np.savez_compressed(path, features=x.astype(np.int8), distance=y.astype(np.int16), ids=ids)
    print(f"학습 퍼즐 {len(problems):,}개, 상태 {len(y):,}개")


def budget(jobs):
    """Section 4: 100,000 / 300,000 / 1,000,000 evaluations, 3,000,000 only if needed."""
    out = C.RESULTS/"budget"
    x, y, ids = data.training_rows()
    data_hash = data.training_hash(x, y, ids)
    best = {}
    for c in linear.candidates(x, y):
        best[c["penalty"]] = min(best.get(c["penalty"], np.inf), c["train_loss"])
    base, budgets = C.WORK/"budget", list(C.BUDGETS)
    while True:
        tasks = [(p, s, b) for b in budgets for p in C.PENALTIES for s in C.BUDGET_SEEDS]
        sr.run_all(base, tasks, jobs)
        rows, losses = [], {}
        for p, s, b in tasks:
            front = sr.front(base, p, s, b, x, y, data_hash)
            top = min(front, key=lambda c: c["train_loss"])
            done = data.read_json(sr.run_folder(base, p, s, b)/"done.json")
            rows.append(dict(penalty=p, max_evals=b, seed=s, used_evals=done["used_evals"],
                             seconds=done["seconds"], train_loss=top["train_loss"],
                             complexity=top["complexity"], equation=top["equation"],
                             linear_loss=best[p]))
            losses.setdefault((p, b), []).append(top["train_loss"])
        chosen, converged = sr.decide_budget(losses, best)
        if chosen:
            break
        budgets.append(converged)       # the next budget to run
    data.write_csv(out/"runs.csv", rows)
    data.write_json(out/"decision.json", dict(max_evals=chosen, converged=converged,
                                              training_sha256=data_hash))
    print(f"max_evals = {chosen:,} ({'수렴' if converged else '수렴하지 않음'}). 계획서에 적으세요.")


def generate(profile):
    if profile.main:
        freeze.require_plan()
    report = {}
    path = profile.create("generation.json")
    known = data.volume1_identities() if profile.main else set()
    before, training = len(known), {p.identity for p in data.training_problems()}
    known |= training
    sources = dict(select="held_out", quality="train", final="phase10", external="external")
    for split in C.SPLITS:
        if profile.main:
            problems, log = data.generate_split(split, known, profile.jobs)
        else:
            problems, log = data.rehearsal_problems(sources[split]), dict(source=sources[split])
        file = profile.path(f"problems_{split}.csv")
        data.save_problems(file, problems)
        report[split] = dict(problems=len(problems), sha256=data.text_digest(file), **log)
    report |= dict(volume1_components=before, training_components=len(training))
    data.write_json(path, report)
    print({k: v["problems"] for k, v in report.items() if isinstance(v, dict)})


# ---- step 6 ------------------------------------------------------------------------------

def train(profile):
    if profile.main:
        freeze.require_plan()
    out = profile.create("candidates.csv")
    max_evals = profile.max_evals
    if not max_evals:
        decision = C.RESULTS/"budget"/"decision.json"
        if not decision.exists():
            raise SystemExit("먼저 'budget' 단계를 실행하세요.")
        max_evals = data.read_json(decision)["max_evals"]
    x, y, ids = data.training_rows()
    data_hash = data.training_hash(x, y, ids)
    base = C.WORK/profile.name/"sr"
    tasks = [(p, s, max_evals) for p in C.PENALTIES for s in profile.sr_seeds]
    sr.run_all(base, tasks, profile.sr_jobs)
    fronts = {(p, s): sr.front(base, p, s, max_evals, x, y, data_hash) for p, s, _ in tasks}
    rows, groups = assemble(linear.candidates(x, y), fronts, x, profile.sr_seeds)
    data.write_csv(out, rows)
    data.write_json(profile.path("groups.json"), groups)
    data.write_json(profile.path("training.json"), dict(
        training_sha256=data_hash, max_evals=max_evals,
        runs=[data.read_json(sr.run_folder(base, *t)/"done.json") for t in tasks]))
    print({g: len(v) for g, v in groups.items()})


def assemble(linear_rows, fronts, x, seeds):
    """Number the candidates and list the members of every selection that will be made."""
    rows, index, groups = [], {}, {}

    def add(group, members):
        for c in members:
            key = c["method"], c["penalty"], c["equation"]
            if key not in index:
                index[key] = len(rows)
                rows.append(dict(candidate=len(rows), **c))
            groups.setdefault(group, []).append(index[key])

    add("LIN", linear_rows)
    pooled = {p: sr.pool([c for s in seeds for c in fronts[p, s]], x) for p in C.PENALTIES}
    for p in C.PENALTIES:
        add("SR", pooled[p])
    for p in C.PENALTIES:
        add(f"LIN_lambda{p}", [c for c in linear_rows if c["penalty"] == p])
        add(f"SR_lambda{p}", pooled[p])
    for s in seeds:
        for p in C.PENALTIES:
            add(f"SR_seed{s}", sr.pool(fronts[p, s], x))
    return rows, groups


# ---- steps 7 to 9 ------------------------------------------------------------------------

def select(profile):
    """Selection for the main comparison and for every required analysis at once."""
    rows = data.read_csv(profile.need("candidates.csv", "train"))
    groups = data.read_json(profile.path("groups.json"))
    out = profile.create("selected.json")
    problems = profile.problems("select")
    allowed = selection.allowed_failures(len(problems))
    equations = [r["equation"] for r in rows]+list(EXPERTS)
    size = [int(r["complexity"]) for r in rows]+[0]*len(EXPERTS)
    unique = list(dict.fromkeys(equations))
    runs = search.run(problems, unique, C.GRID, jobs=profile.jobs, progress="선택")
    where = [unique.index(e) for e in equations]
    groups |= {e: [len(rows)+i] for i, e in enumerate(EXPERTS)}

    failures, score = runs.failed.sum(-1), runs.log_expanded.mean(-1)
    data.write_csv(profile.path("w_curve.csv"), [
        dict(candidate=i, method=rows[i]["method"] if i < len(rows) else e,
             penalty=rows[i]["penalty"] if i < len(rows) else "", equation=e, w=w/100,
             problems=len(problems), failures=int(failures[where[i], k]),
             unfinished=int(runs.unfinished[where[i], k].sum()),
             geomean_expanded=round(float(np.exp(score[where[i], k])), 4))
        for i, e in enumerate(equations) for k, w in enumerate(C.GRID)])

    selected, chosen_logs = {}, {}
    for name, members in groups.items():
        at = [where[i] for i in members]
        pick = selection.choose(runs[at], C.GRID, [size[i] for i in members], allowed)
        if pick is None:
            selected[name] = None       # no candidate reaches the selection quality
            continue
        i = members[pick["candidate"]]
        w, failed, fine = selection.refine(problems, equations[i], pick["weight"], allowed,
                                           profile.jobs)
        chosen_logs[name] = fine.log_expanded
        selected[name] = dict(
            candidate=i, equation=equations[i], complexity=size[i],
            penalty=rows[i]["penalty"] if i < len(rows) else None,
            train_loss=float(rows[i]["train_loss"]) if i < len(rows) else None,
            grid_weight=pick["weight"], weight=w, selection_failures=failed,
            selection_geomean=float(np.exp(fine.log_expanded.mean())),
            fewest_expansions=members[pick["leader"]], within_one_se=pick["within_one_se"],
            eligible=pick["eligible"])
    data.write_csv(profile.path("loss_vs_search.csv"),
                   list(loss_correlation(rows, groups, where, runs, allowed)))
    result = dict(problems=len(problems), allowed_failures=allowed, groups=selected)
    if all(m in chosen_logs for m in MAIN_GROUPS):
        result["selection_R"] = float(np.exp((chosen_logs["SR"]-chosen_logs["LIN"]).mean()))
    data.write_json(out, result)
    for name in (*MAIN_GROUPS, *EXPERTS):
        print(name, selected[name] and {k: selected[name][k] for k in
                                        ("equation", "weight", "selection_geomean")})


def loss_correlation(rows, groups, where, runs, allowed):
    """Section 6: does a lower training loss mean fewer expansions?"""
    for p in C.PENALTIES:
        for method in MAIN_GROUPS:
            pairs = []
            for i in groups[f"{method}_lambda{p}"]:
                k = selection.best_weight(runs[where[i]], C.GRID, allowed)
                if k is not None:
                    pairs.append((float(rows[i]["train_loss"]),
                                  runs[where[i], k].log_expanded.mean()))
            rho = spearmanr(*zip(*pairs)).statistic if len(pairs) > 2 else np.nan
            yield dict(method=method, penalty=p, candidates=len(groups[f"{method}_lambda{p}"]),
                       eligible=len(pairs), spearman=round(float(rho), 4))


def quality(profile):
    chosen = data.read_json(profile.need("selected.json", "select"))["groups"]
    out = profile.create("quality.json")
    problems = profile.problems("quality")
    limit = C.QUALITY_FAILURES if profile.main else verdict.failure_limit(len(problems))
    cache, result = {}, {}
    for name, s in chosen.items():
        if s is None:
            result[name] = None
            continue
        key = s["equation"], s["weight"]
        if key not in cache:
            cache[key] = selection.check_quality(problems, *key, limit, profile.jobs)
        result[name] = cache[key]
    data.write_json(out, dict(problems=len(problems), limit=limit, groups=result))
    for name in (*MAIN_GROUPS, *EXPERTS):
        print(name, result[name])


def freeze_model(profile):
    """Everything the final problems will be run with. Commit the file afterwards."""
    chosen = data.read_json(profile.need("selected.json", "select"))["groups"]
    checked = data.read_json(profile.need("quality.json", "quality"))["groups"]
    out = profile.create("model.json")
    splits = {s: profile.path(f"problems_{s}.csv") for s in C.SPLITS}
    identities = [p.identity for s in C.SPLITS for p in profile.problems(s)]
    identities += [p.identity for p in data.training_problems()]
    if profile.main:
        identities += data.volume1_identities()
    if len(set(identities)) != len(identities):
        raise SystemExit("분할 사이, 학습 자료 또는 1편 자료와 중복된 성분이 있습니다.")
    data.write_json(out, dict(
        code_sha256=freeze.code_hash(),
        training_sha256=data.read_json(profile.path("training.json"))["training_sha256"],
        problems_sha256={s: data.text_digest(p) for s, p in splits.items()},
        duplicates=0,
        methods={name: s and dict(equation=s["equation"], complexity=s["complexity"],
                                  penalty=s["penalty"], weight=checked[name]["weight"],
                                  quality_passed=checked[name]["passed"])
                 for name, s in chosen.items()}))
    print(f"{out.relative_to(C.ROOT)}을 커밋한 뒤 'final'을 실행하세요.")


# ---- steps 10 and 11 ---------------------------------------------------------------------

def frozen(profile, split):
    path = profile.need("model.json", "freeze")
    model = freeze.require_model(path) if profile.main else data.read_json(path)
    if data.text_digest(profile.path(f"problems_{split}.csv")) != model["problems_sha256"][split]:
        raise SystemExit(f"{split} 문제 파일이 동결한 해시와 다릅니다.")
    return model["methods"], profile.problems(split)


def summarize(name, runs, method, weight, baseline=None):
    """Section 6 columns for one method. Failed searches stay in the expansion counts."""
    e, solved = runs.expanded, ~runs.unfinished
    n, failures = len(e), int(runs.failed.sum())
    row = dict(method=name, equation=method["equation"], w=weight/100,
               complexity=method["complexity"] or "", problems=n, failures=failures,
               unfinished=int(runs.unfinished.sum()), optimal_rate=1-failures/n,
               optimal_rate_lower=verdict.lower_bound(failures, n),
               mean_extra_moves=float((runs.cost-runs.distance)[solved].mean()),
               geomean_expanded=float(np.exp(runs.log_expanded.mean())),
               mean_expanded=float(e.mean()), median_expanded=float(np.median(e)),
               p95_expanded=float(np.quantile(e, .95)))
    compared = dict.fromkeys(("R_vs_linear", "wins", "ties", "losses"), "")
    if baseline is not None:            # blank when no linear formula kept the quality
        compared = dict(R_vs_linear=float(np.exp((runs.log_expanded-baseline.log_expanded).mean())),
                        wins=int((e < baseline.expanded).sum()),
                        ties=int((e == baseline.expanded).sum()),
                        losses=int((e > baseline.expanded).sum()))
    return row | compared


def main_methods(methods):
    """First table: SR, linear, and both experts at w = 1 and at the selected weight."""
    table = {name: (methods[name], methods[name]["weight"]) for name in MAIN_GROUPS
             if methods[name]}
    for e in EXPERTS:
        table[f"{e}_w1"] = methods[e] or dict(equation=e, complexity=0), 100
        if methods[e]:
            table[e] = methods[e], methods[e]["weight"]
    return table


def run_table(problems, table, jobs, **rule):
    return {name: search.run(problems, [m["equation"]], [w], jobs=jobs, **rule)[0, 0]
            for name, (m, w) in table.items()}


def check_paths(problems, method, weight, runs):
    """Replay every path with the first study's Board, which shares no code with the kernel."""
    for i, p in enumerate(problems):
        if runs.unfinished[i]:
            continue
        board = Board(C.N, [Vehicle("HV"[a], lane, length) for a, lane, length in p.cars])
        _, expanded, path = search.solve(p, method["equation"], weight)
        if (expanded != runs.expanded[i] or path[0] != p.key or not board.goal(path[-1])
                or len(path)-1 != runs.cost[i] or runs.cost[i] < p.distance
                or any(b not in board.neighbors(a) for a, b in zip(path, path[1:]))):
            raise RuntimeError(f"invalid path for component {p.seed}")


def judge(methods, runs, limit):
    """Section 2. A method without any formula of selection quality fails the quality step."""
    ok = {m: m in runs and bool(methods[m]["quality_passed"] and runs[m].failed.sum() <= limit)
          for m in MAIN_GROUPS}
    unfinished = int(sum(runs[m].unfinished.sum() for m in MAIN_GROUPS if m in runs))
    result, low, high = dict(failure_limit=limit, quality=ok, unfinished=unfinished), None, None
    if all(m in runs for m in MAIN_GROUPS):
        r, low, high = verdict.bootstrap(runs["SR"].log_expanded-runs["LIN"].log_expanded)
        result |= dict(R=r, ci95=[low, high])
    result["answer"], result["conclusion"] = verdict.decide(ok["SR"], ok["LIN"], low, high,
                                                            unfinished)
    return result


def final(profile):
    """The decision. Runs once."""
    methods, problems = frozen(profile, "final")
    out = profile.create("verdict.json")
    table = main_methods(methods)
    runs = run_table(problems, table, profile.jobs)
    data.write_csv(profile.path("final_runs.csv"), [
        dict(seed=p.seed, distance=p.distance,
             **{f"{name}_{k}": int(getattr(r, k)[i]) for name, r in runs.items()
                for k in ("expanded", "cost", "outcome")}) for i, p in enumerate(problems)])
    base = runs.get("LIN")
    data.write_csv(profile.path("final_summary.csv"),
                   [summarize(name, r, *table[name], base) for name, r in runs.items()])
    for m in MAIN_GROUPS:
        if m in runs:
            check_paths(problems, *table[m], runs[m])
    limit = C.FINAL_FAILURES if profile.main else verdict.failure_limit(len(problems))
    result = dict(problems=len(problems), **judge(methods, runs, limit))
    if "R" in result:
        result["selection_R"] = data.read_json(profile.path("selected.json"))["selection_R"]
    data.write_json(out, result)
    print(result)


def analyses(profile):
    """Required secondary analyses of section 6. All formulas and weights were frozen before."""
    profile.need("verdict.json", "final")
    methods, problems = frozen(profile, "final")
    out = profile.create("analyses.csv")
    pair = {m: (methods[m], methods[m]["weight"]) for m in MAIN_GROUPS if methods[m]}
    rows = []

    def add(label, table, runs):
        base = next((r for name, r in runs.items() if name.startswith("LIN")), None)
        rows.extend(dict(analysis=label, **summarize(name, r, *table[name], base))
                    for name, r in runs.items())

    add("fifo_ties", pair, run_table(problems, pair, profile.jobs, fifo=True))
    add("rounded_output", pair, run_table(problems, pair, profile.jobs, rounded=True))
    for low, high in C.DISTANCE_BINS:
        part = [p for p in problems if low <= p.distance <= high]
        if part:
            add(f"distance_{low}_{high}", pair, run_table(part, pair, profile.jobs))
    for p in C.PENALTIES:
        table = {f"{m}_lambda{p}": (methods[f"{m}_lambda{p}"], methods[f"{m}_lambda{p}"]["weight"])
                 for m in MAIN_GROUPS if methods[f"{m}_lambda{p}"]}
        add(f"loss_lambda{p}", table, run_table(problems, table, profile.jobs))
    seeds = {n: (m, m["weight"]) for n, m in methods.items() if n.startswith("SR_seed") and m}
    if "LIN" in pair and seeds:
        table = {"LIN": pair["LIN"], **seeds}
        runs = run_table(problems, table, profile.jobs)
        add("sr_seeds", table, runs)
        ratio = np.array([runs[n].log_expanded-runs["LIN"].log_expanded for n in seeds])
        r, low, high = verdict.bootstrap_seeds(ratio)
        data.write_json(profile.path("sr_seeds.json"), dict(
            R=r, ci95=[low, high], seeds=list(seeds),
            without_formula=[n for n, m in methods.items() if n.startswith("SR_seed") and not m],
            R_by_seed={n: float(np.exp(v.mean())) for n, v in zip(seeds, ratio)}))
    _, external = frozen(profile, "external")
    table = main_methods(methods)
    add("external", table, run_table(external, table, profile.jobs))
    data.write_csv(out, rows)
    print(f"{len(rows)}행을 {out.relative_to(C.ROOT)}에 저장했습니다.")


def timing(profile, limit=None):
    """One thread, methods in random order for every problem and repeat.

    Short searches run up to ten times per measurement, so the call overhead stays small."""
    from platform import processor
    from random import Random
    from time import perf_counter_ns
    profile.need("verdict.json", "final")
    methods, problems = frozen(profile, "final")
    out = profile.create("timing.csv")
    problems, table, rng = problems[:limit], main_methods(methods), Random(C.TIMING_SEED)
    ws = kernel.workspace(19)
    programs = {n: (search.EXPERTS.get(m["equation"], kernel.FORMULA),
                    *((np.zeros(0, np.int64), np.zeros(0)) if m["equation"] in search.EXPERTS
                      else (parse(m["equation"]).ops, parse(m["equation"]).vals)), w/100)
                for n, (m, w) in table.items()}
    total = {n: np.zeros((C.TIMING_REPEATS, len(problems))) for n in table}
    inner = {n: np.ones(len(problems), int) for n in table}
    for rep in range(-1, C.TIMING_REPEATS):         # the first pass warms up and is dropped
        order = rng.sample(range(len(problems)), len(problems))
        for i in order:
            p = problems[i]
            for n in rng.sample(list(table), len(table)):
                begin = perf_counter_ns()
                outcome, expanded = kernel.repeat_search(p.array, p.key, *programs[n],
                                                         C.EXPANSION_LIMIT, ws, inner[n][i])
                spent = perf_counter_ns()-begin
                if outcome == kernel.GROW:
                    raise RuntimeError("timing workspace is too small")
                if rep < 0:
                    inner[n][i] = min(10, max(1, 2000//max(expanded, 1)))
                else:
                    total[n][rep, i] = spent/inner[n][i]/1000
    rows = []
    for n, t in total.items():
        per_problem = t.mean(0)
        rows.append(dict(method=n, problems=len(problems), repeats=C.TIMING_REPEATS,
                         mean_us=per_problem.mean(), median_us=np.median(per_problem),
                         geomean_us=np.exp(np.log(per_problem).mean()), cpu=processor()))
    data.write_csv(out, rows)
    for r in rows:
        print(r["method"], round(r["mean_us"], 1), "us")
