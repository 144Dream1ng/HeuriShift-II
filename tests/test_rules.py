"""Sections 2, 4 and 5 as executable rules."""
import numpy as np
import pytest

from heurishift2 import config as C
from heurishift2 import freeze, kernel, search, selection, sr, stages, verdict
from heurishift2.search import Runs


def make_runs(expanded, failures):
    """expanded[c][w] is a base level, failures[c][w] a count of failed problems."""
    expanded, failures = np.array(expanded, float), np.array(failures)
    n = 2000
    noise = np.exp(np.random.default_rng(0).normal(0, .3, n))
    e = np.maximum(1, np.round(expanded[..., None]*noise*1000)).astype(np.int64)
    cost = np.full(e.shape, 5)
    for index in np.ndindex(failures.shape):
        cost[index][:failures[index]] = 6
    return Runs(np.zeros(e.shape, np.int8), e, cost, np.full(n, 5))


# ---- section 2 ----

def test_failure_limits_of_the_plan():
    assert verdict.failure_limit(8000) == C.FINAL_FAILURES == 62
    assert verdict.failure_limit(2000) == C.QUALITY_FAILURES == 11
    assert verdict.failure_limit(1000) == 3
    assert verdict.failure_limit(100) == -1


@pytest.mark.parametrize("low, high, answer, words", [
    (.80, .90, "예", "10% 이상 줄였다"), (.85, .95, "유보", "가릴 수 없다"),
    (.90, .95, "유보", "가릴 수 없다"), (.91, .99, "아니요", "SR의 확장 수가 더 적었지만"),
    (.95, 1.05, "아니요", "우열은 불확실"), (1., 1.2, "아니요", "우열은 불확실"),
    (1.01, 1.10, "아니요", "차이는 10% 미만"), (1.05, 1.15, "아니요", "이상인지는 불확실"),
    (1.12, 1.2, "아니요", "오히려 선형식")])
def test_decision_table(low, high, answer, words):
    got = verdict.decide(True, True, low, high)
    assert got[0] == answer and words in got[1]


def test_quality_comes_first():
    assert verdict.decide(False, True, .7, .8)[0] == "입증되지 않음"
    assert verdict.decide(True, False, .7, .8)[0] == "유보"
    assert verdict.decide(False, False, .7, .8)[0] == "유보"
    assert verdict.decide(True, True, .7, .8, unfinished=1)[0] == "유보"


def test_bootstrap_matches_a_direct_computation():
    d = np.random.default_rng(3).normal(.1, .4, 300)
    r, low, high = verdict.bootstrap(d, draws=2000)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    means = [d[rng.integers(300, size=300)].mean() for _ in range(2000)]
    assert r == pytest.approx(np.exp(d.mean()))
    assert (low, high) == pytest.approx(tuple(np.exp(np.quantile(means, [.025, .975]))))


def test_seed_bootstrap_is_wider_than_component_bootstrap():
    rng = np.random.default_rng(4)
    ratio = rng.normal(0, .3, 400)+rng.normal(0, .2, (10, 1))
    _, low, high = verdict.bootstrap_seeds(ratio, draws=2000)
    _, a, b = verdict.bootstrap(ratio.mean(0), draws=2000)
    assert high-low > 2*(b-a)


# ---- section 5 ----

def test_grid_and_fine_weights():
    assert len(C.GRID) == 23 and C.GRID[0] == 10 and C.GRID[-1] == 200
    assert selection.fine_weights(100) == list(range(95, 126))
    assert selection.fine_weights(200) == list(range(175, 201))
    assert selection.fine_weights(10) == list(range(10, 16))


def test_selection_quality_limit():
    assert selection.allowed_failures(2000) == 6
    assert selection.allowed_failures(678) == 2         # the archived rehearsal


def test_best_weight_needs_quality():
    runs = make_runs([[9, 7, 5]], [[0, 6, 7]])
    assert selection.best_weight(runs[0], (90, 95, 100), 6) == 1
    assert selection.best_weight(make_runs([[9, 7]], [[7, 8]])[0], (90, 95), 6) is None
    assert selection.best_weight(make_runs([[7, 7]], [[0, 0]])[0], (90, 95), 6) == 0


@pytest.mark.parametrize("gap, candidate, close", [(.9, 1, 2), (1.1, 0, 1)])
def test_one_standard_error_rule_prefers_the_simple_formula(gap, candidate, close):
    """Candidate 1 trails by `gap` standard errors, 2 is far slower and 3 fails the quality."""
    runs = make_runs([[500.], [500.], [600.], [400.]], [[0], [0], [0], [9]])
    z = np.random.default_rng(5).normal(size=2000)
    z = (z-z.mean())/z.std(ddof=1)*.5
    runs.expanded[1] = np.round(runs.expanded[0]*np.exp(z+gap*.5/np.sqrt(2000)))
    pick = selection.choose(runs, (100,), [13, 7, 3, 1], 6)
    assert (pick["candidate"], pick["leader"]) == (candidate, 0)
    assert (pick["within_one_se"], pick["eligible"]) == (close, 3)


def test_no_formula_reaches_the_quality():
    assert selection.choose(make_runs([[5.]], [[9]]), (100,), [3], 6) is None


@pytest.mark.parametrize("failures, weight, passed, tries", [
    ([11], 100, True, 1), ([12, 11], 95, True, 2), ([20, 15, 12, 3], 85, True, 4),
    ([20, 15, 13, 12], 85, False, 4)])
def test_quality_retries(monkeypatch, failures, weight, passed, tries):
    calls = iter(failures)
    monkeypatch.setattr(selection, "run", lambda p, e, w, jobs: make_runs([[5.]], [[next(calls)]]))
    got = selection.check_quality([], "x0", 100, C.QUALITY_FAILURES, 1)
    assert (got["weight"], got["passed"], len(got["history"])) == (weight, passed, tries)


# ---- section 4 ----

def test_pool_drops_duplicates_and_cycles_through_complexities():
    x = np.random.default_rng(6).integers(0, 6, (300, 5)).astype(float)
    make = lambda text, size, value: dict(equation=text, complexity=size, train_loss=value)
    front = [make("x0 + 1.0", 3, 3.), make("x0 + 1.001", 3, 2.9), make("x1 + 1.0", 3, 3.1),
             make("x3 + x2 * 0.5", 5, 1.), make("x3 + x2 * 0.6", 5, 1.1), make("x3", 1, 5.)]
    names = lambda keep: [c["equation"] for c in sr.pool(front, x, keep)]
    assert names(25) == ["x3 + x2 * 0.5", "x0 + 1.001", "x3", "x3 + x2 * 0.6", "x1 + 1.0"]
    assert names(3) == ["x3 + x2 * 0.5", "x0 + 1.001", "x3"]


def losses(table):
    return {(p, b): [v]*5 for b, v in table.items() for p in C.PENALTIES}


def test_budget_decision():
    linear = {1: 1.3, 10: 1.3}
    steady = {100_000: 1.25, 300_000: 1.245, 1_000_000: 1.24}
    assert sr.decide_budget(losses(steady), linear) == (100_000, True)
    late = {100_000: 1.29, 300_000: 1.25, 1_000_000: 1.245}
    assert sr.decide_budget(losses(late), linear) == (300_000, True)
    falling = {100_000: 1.29, 300_000: 1.25, 1_000_000: 1.2}
    assert sr.decide_budget(losses(falling), linear) == (None, 3_000_000)
    assert sr.decide_budget(losses({**falling, 3_000_000: 1.195}), linear) == (1_000_000, True)
    assert sr.decide_budget(losses({**falling, 3_000_000: 1.1}), linear) == (3_000_000, False)
    one_bad = losses(steady)
    one_bad[10, 100_000] = [1.2, 1.2, 1.2, 1.2, 1.31]        # one seed behind the linear formula
    assert sr.decide_budget(one_bad, linear) == (300_000, True)


# ---- section 6 ----

def test_comparison_is_blank_without_a_linear_formula():
    one = search.Runs(np.zeros(2, np.int8), np.array([3, 4]), np.array([2, 2]), np.array([2, 2]))
    row = stages.summarize("SR", one, dict(equation="x0", complexity=1), 100)
    assert row["R_vs_linear"] == row["wins"] == ""


@pytest.mark.parametrize("sr, lin, answer", [      # None: no formula, else quality_passed
    (None, True, "입증되지 않음"), (None, False, "유보"), (True, None, "유보"),
    (None, None, "유보"), (False, True, "입증되지 않음"), (True, False, "유보"),
    (True, True, "아니요"),
])
def test_verdict_when_a_method_is_missing_or_fails(sr, lin, answer):
    passed = {m: q for m, q in (("SR", sr), ("LIN", lin)) if q is not None}
    n = 400
    run = search.Runs(np.zeros(n, np.int8), np.arange(n)+5, np.full(n, 2), np.full(n, 2))
    result = stages.judge({m: dict(quality_passed=q) for m, q in passed.items()},
                          dict.fromkeys(passed, run), 0)
    assert result["answer"] == answer
    assert ("R" in result) == (len(passed) == 2)


def test_unfinished_search_holds_the_verdict_even_without_sr():
    run = search.Runs(np.array([0, kernel.LIMIT], np.int8), np.array([3, 4]), np.array([2, -1]),
                      np.array([2, 2]))
    result = stages.judge(dict(SR=None, LIN=dict(quality_passed=True)), dict(LIN=run), 1)
    assert result["answer"] == "유보" and result["unfinished"] == 1


# ---- section 8 ----

def test_plan_status():
    assert not freeze.plan_is_frozen("**상태** · v0.4.1, 동결 전. 신규 문제를")
    assert freeze.plan_is_frozen("# 제목\n\n**상태** · v1.0, 동결. 2027-01-02")
    assert not freeze.plan_is_frozen("동결")


def test_main_run_refuses_to_start_before_the_freeze(monkeypatch):
    monkeypatch.setattr(freeze, "plan_is_frozen", lambda text: False)
    with pytest.raises(SystemExit, match="동결"):
        freeze.require_plan()


def test_final_run_refuses_changed_code(monkeypatch, tmp_path):
    path = tmp_path/"model.json"
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(freeze, "code_hash", lambda: "current")
    with pytest.raises(SystemExit, match="커밋"):
        freeze.require_model(path)                          # missing
    path.write_text('{"code_sha256": "older"}')
    monkeypatch.setattr(freeze, "committed", lambda p: True)
    with pytest.raises(SystemExit, match="코드"):
        freeze.require_model(path)
    path.write_text('{"code_sha256": "current"}')
    assert freeze.require_model(path) == {"code_sha256": "current"}
    monkeypatch.setattr(freeze, "committed", lambda p: p == path)
    with pytest.raises(SystemExit, match="코드"):
        freeze.require_model(path)                          # uncommitted code


def test_seeds_and_limits_match_the_plan():
    """Section 8: the numbers in the code appear in the plan."""
    text = C.PLAN.read_text(encoding="utf-8")
    numbers = [f"{C.SPLITS[s][1]:,}" for s in C.SPLITS]+[str(C.SPLITS[s][2]) for s in C.SPLITS]
    numbers += [f"{C.EXPANSION_LIMIT:,}회", f"default_rng({C.BOOTSTRAP_SEED})", "201~210",
                "101~105", f"{C.TRAIN_ROWS:,}", f"{C.TRAIN[0]:,}", f"{C.TRAIN[1]:,}",
                f"Random({C.TRAIN[2]})", f"default_rng([{C.TRAIN_STATE_SEED}, 성분 시드])",
                C.TRAIN_SHA256, f"최대 최단거리 {C.MIN_MAX_DISTANCE} 이상",
                f"{C.BOOTSTRAP_DRAWS:,}회"]
    assert [n for n in numbers if n not in text] == []
    assert kernel.N == C.N == 6
