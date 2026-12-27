import numpy as np
import pytest

from heurishift2 import linear
from heurishift2.formula import loss, parse


@pytest.mark.parametrize("text, size", [
    ("x0", 1), ("x3 + 1.3492838", 3), ("x3 - -1.0238643", 3), ("sqrtabs(x0) + x3", 4),
    ("(x3 + 0.6568398) * 1.505231", 5), ("max(square(logabs1(x3)), 1.0201792) + x1", 7),
    ("0.1 + 0.2 * x1", 5), ("-0.1 + -0.2 * x1 + 3e-05 * x2 + 0.4 * x4", 13)])
def test_complexity(text, size):
    assert parse(text).complexity == size


def test_values():
    x = np.array([[1., 2., 3., 4., 5.], [0., 0., 0., 0., 0.]])
    f = parse("abs(x0 - x1) + square(x2) / min(x3, x4) - max(sqrtabs(-4.0), logabs1(x0))")
    assert f(x)[0] == pytest.approx(1+9/4-2)
    assert np.isnan(f(x)[1])
    assert np.isnan(parse("max(x0 / x0, 1.0)")(x)[1])       # NaN is never hidden by max


@pytest.mark.parametrize("text", ["x5", "y0", "x0 ** 3", "exp(x0)", "__import__('os')", "x0 +",
                                  "min(x0)", "True", "x0 if x1 else x2", "1e999"])
def test_rejects_everything_else(text):
    with pytest.raises(ValueError):
        parse(text)


def test_overestimates_cost_more():
    prediction, target = np.array([3., 1.]), np.array([2., 2.])
    assert loss(prediction, target, 1) == 1
    assert loss(prediction, target, 10) == 5.5


@pytest.mark.parametrize("penalty", [1, 10])
def test_linear_fit_is_optimal(penalty):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 6, (4000, 2)).astype(float)
    y = 1+.7*x[:, 0]-.3*x[:, 1]+rng.gumbel(size=4000)
    beta = linear.fit(x, y, penalty)
    value = lambda b: loss(b[0]+x@b[1:], y, penalty)
    e = beta[0]+x@beta[1:]-y
    gradient = np.column_stack([np.ones(4000), x]).T@(np.where(e > 0, penalty, 1)*e)
    assert np.abs(gradient/4000).max() < 1e-9
    assert all(value(beta) <= value(beta+d) for d in rng.normal(0, .01, (200, 3)))


def test_fifty_linear_candidates():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 6, (500, 5)).astype(float)
    rows = linear.candidates(x, x.sum(1)+rng.normal(size=500))
    assert len(rows) == 50 and len({(r["penalty"], r["equation"]) for r in rows}) == 50
    assert {r["complexity"] for r in rows} == {5, 9, 13}
