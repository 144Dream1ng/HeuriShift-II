"""Decision rules (section 2). Texts are the plan's own wording."""
import numpy as np
from scipy.stats import beta

from . import config as C


def lower_bound(failures, problems, alpha=C.QUALITY_ALPHA):
    """One-sided Clopper-Pearson lower bound of the optimal-solution rate."""
    successes = problems-failures
    return float(beta.ppf(alpha, successes, failures+1)) if successes else 0.


def failure_limit(problems):
    """Largest failure count whose lower bound is still 99 %, or -1."""
    k = -1
    while k+1 < problems and lower_bound(k+1, problems) >= C.QUALITY_TARGET:
        k += 1
    return k


def bootstrap(log_ratio, seed=C.BOOTSTRAP_SEED, draws=C.BOOTSTRAP_DRAWS, block=100):
    """R and its paired percentile interval. Blocks only limit memory."""
    rng, n = np.random.default_rng(seed), len(log_ratio)
    means = np.concatenate([log_ratio[rng.integers(n, size=(min(block, draws-i), n))].mean(1)
                            for i in range(0, draws, block)])
    low, high = np.quantile(means, [.025, .975])
    return tuple(float(np.exp(v)) for v in (log_ratio.mean(), low, high))


def bootstrap_seeds(log_ratio, seed=C.SEED_BOOTSTRAP_SEED, draws=C.BOOTSTRAP_DRAWS):
    """log_ratio[SR seed, problem]. Resamples seeds and components together."""
    rng, (s, n) = np.random.default_rng(seed), log_ratio.shape
    means = np.empty(draws)
    for b in range(draws):
        rows = np.bincount(rng.integers(s, size=s), minlength=s)/s
        means[b] = (rows@log_ratio)[rng.integers(n, size=n)].mean()
    low, high = np.quantile(means, [.025, .975])
    return tuple(float(np.exp(v)) for v in (log_ratio.mean(), low, high))


def detail(low, high):
    """Stage 3. The five cases cover every interval with low > 0.9."""
    inverse = 1/C.MARGIN
    if low >= inverse:
        return "오히려 선형식의 확장 수가 10% 이상 적었다."
    if low > 1:
        if high >= inverse:
            return "선형식의 확장 수가 더 적었다. 차이가 10% 이상인지는 불확실하다."
        return "선형식의 확장 수가 더 적었지만 차이는 10% 미만이다."
    if high >= 1:
        return "우열은 불확실하다."
    return "SR의 확장 수가 더 적었지만 차이는 10% 미만이다."


def decide(sr_ok, linear_ok, low, high, unfinished=0):
    """Returns (answer, conclusion). *_ok covers the quality check and the final problems."""
    if unfinished:
        return "유보", (f"끝나지 않은 탐색이 {unfinished}건 있어 RQ1을 유보한다"
                      f"(확장 한도 {C.EXPANSION_LIMIT:,}회).")
    if not linear_ok:
        return "유보", "선형식이 품질 조건에 미달해 비교 기준이 없으므로 RQ1을 유보한다."
    if not sr_ok:
        return "입증되지 않음", ("SR이 품질 조건을 지킨다는 것을 보이지 못했으므로 "
                           "RQ1은 입증되지 않았다.")
    if high <= C.MARGIN:
        return "예", "SR 수식은 품질을 지키면서 확장 수를 10% 이상 줄였다."
    if low > C.MARGIN:
        return "아니요", ("SR 수식은 선형식보다 확장 수를 10% 이상 줄이지 못했다. "
                       + detail(low, high))
    return "유보", "10% 이상 줄이는지 이 표본으로는 가릴 수 없다."
