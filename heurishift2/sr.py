"""PySR runs, budget decision and candidate pooling (section 4)."""
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from statistics import median
from time import perf_counter

import numpy as np

from . import config as C
from .data import read_csv, read_json, training_hash, training_rows, write_csv, write_json
from .formula import loss, parse

LOSS = {1: "L2DistLoss()", 10: "over10(p, t) = (e = p - t; e > 0 ? 10 * e^2 : e^2)"}


def eval_counter():
    """PySR logger that only reads the evaluation count, which PySR does not return."""
    from pysr import jl
    from pysr.logger_specs import AbstractLoggerSpec

    if not jl.seval("isdefined(Main, :EvalCounter)"):
        jl.seval("""
        begin
            struct EvalCounter <: SymbolicRegression.AbstractSRLogger
                total::Base.RefValue{Float64}
            end
            function SymbolicRegression.LoggingModule.logging_callback!(
                    c::EvalCounter; state, kws...)
                c.total[] = sum(sum, state.num_evals)
                return nothing
            end
        end""")

    class Counter(AbstractLoggerSpec):
        def create_logger(self):
            self.julia = jl.seval("EvalCounter(Ref(0.0))")
            return self.julia

        def write_hparams(self, logger, hparams):
            pass

        def close(self, logger):
            pass

        @property
        def total(self):
            return float(jl.seval("c -> c.total[]")(self.julia))

    return Counter()


def fit(x, y, penalty, seed, max_evals):
    """One deterministic run. Returns the Pareto front and run statistics."""
    import pysr
    import sympy as sp

    counter = eval_counter()
    model = pysr.PySRRegressor(
        binary_operators=["+", "-", "*", "/", "min", "max"],
        unary_operators=["abs", "square", "sqrtabs(x) = sqrt(abs(x))",
                         "logabs1(x) = log1p(abs(x))"],
        extra_sympy_mappings={"sqrtabs": lambda v: sp.sqrt(sp.Abs(v)),
                              "logabs1": lambda v: sp.log(1+sp.Abs(v))},
        elementwise_loss=LOSS[penalty], maxsize=C.MAX_COMPLEXITY, maxdepth=C.MAX_COMPLEXITY,
        populations=8, ncycles_per_iteration=100, batching=True, batch_size=256, parsimony=0.,
        niterations=10_000_000, max_evals=max_evals, timeout_in_seconds=None,
        deterministic=True, parallelism="serial", random_state=seed, logger_spec=counter,
        model_selection="accuracy", progress=False, verbosity=0, temp_equation_file=True,
        input_stream="devnull")
    begin = perf_counter()
    model.fit(x, y)
    stats = dict(penalty=penalty, seed=seed, max_evals=max_evals, used_evals=counter.total,
                 seconds=round(perf_counter()-begin, 1), pysr=pysr.__version__,
                 backend=str(pysr.jl.seval("string(pkgversion(SymbolicRegression))")),
                 julia=str(pysr.jl.seval("string(VERSION)")))
    front = [dict(complexity=int(r.complexity), pysr_loss=float(r.loss), equation=r.equation)
             for r in model.equations_.itertuples()]
    return front, stats


def run_folder(base, penalty, seed, max_evals):
    return base/f"l{penalty}_e{max_evals}_s{seed}"


def worker(base, tasks):
    x, y, ids = training_rows()
    data_hash = training_hash(x, y, ids)
    for penalty, seed, max_evals in tasks:
        folder = run_folder(base, penalty, seed, max_evals)
        front, stats = fit(x, y, penalty, seed, max_evals)
        write_csv(folder/"front.csv", front)
        write_json(folder/"done.json", {**stats, "training_sha256": data_hash})
        print(f"{folder.name}: {stats['used_evals']:.0f} evals, {stats['seconds']} s", flush=True)


def run_all(base, tasks, jobs=1):
    """Finish the missing runs. Each worker is its own process with its own Julia."""
    missing = [t for t in tasks if not (run_folder(base, *t)/"done.json").exists()]
    print(f"{len(tasks)-len(missing)} of {len(tasks)} runs already done", flush=True)
    if missing:
        shards = [missing[i::jobs] for i in range(min(jobs, len(missing)))]
        procs = [subprocess.Popen([sys.executable, "-m", "heurishift2", "_worker", str(base),
                                   *("/".join(map(str, t)) for t in shard)], cwd=C.ROOT)
                 for shard in shards]
        if any([p.wait() for p in procs]):
            raise RuntimeError("a PySR worker failed; finished runs are kept, rerun to resume")


def front(base, penalty, seed, max_evals, x, y, data_hash):
    """Candidates of a finished run with losses recomputed on all rows in float64."""
    folder, out = run_folder(base, penalty, seed, max_evals), []
    if read_json(folder/"done.json")["training_sha256"] != data_hash:
        raise RuntimeError(f"{folder} was trained on different rows")
    for r in read_csv(folder/"front.csv"):
        f = parse(r["equation"])
        if f.complexity != int(r["complexity"]):
            raise RuntimeError(f"complexity mismatch for {f.text}")
        value = loss(f(x), y, penalty)
        if np.isfinite(value):
            out.append(dict(method="SR", penalty=penalty, seed=seed, equation=f.text,
                            complexity=f.complexity, train_loss=value))
    return out


# ---- budget ------------------------------------------------------------------------------

def decide_budget(losses, linear):
    """losses[penalty, budget] = best loss per seed; linear[penalty] = best linear loss.

    Returns (budget, converged), or (None, budget to run next)."""
    for budget, larger in zip(C.BUDGETS, C.BUDGETS[1:]+(C.BUDGET_FALLBACK,)):
        passed = True
        for penalty in C.PENALTIES:
            here = losses[penalty, budget]
            if not all(v < linear[penalty] for v in here):
                passed = False
                continue
            if (penalty, larger) not in losses:
                return None, larger
            now, then = median(here), median(losses[penalty, larger])
            passed &= (now-then)/now < C.BUDGET_PLATEAU
        if passed:
            return budget, True
    return C.BUDGET_FALLBACK, False


# ---- pooling -----------------------------------------------------------------------------

def pool(candidates, x, keep=C.SR_KEEP):
    """Section 4, steps 1-3, for the fronts of one penalty."""
    ordered = sorted(candidates, key=lambda c: (c["train_loss"], c["complexity"], c["equation"]))
    kept, outputs = [], []
    for c in ordered:
        out = parse(c["equation"])(x)
        if all(np.sqrt(np.mean((out-o)**2)) >= C.SR_DUPLICATE_RMS for o in outputs):
            kept.append(c)
            outputs.append(out)
    levels = defaultdict(list)
    for c in kept:
        levels[c["complexity"]].append(c)
    chosen = []
    while len(chosen) < keep and any(levels.values()):
        for size in sorted(levels, reverse=True):
            if levels[size] and len(chosen) < keep:
                chosen.append(levels[size].pop(0))
    return chosen
