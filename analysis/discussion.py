"""논문 IV장 6절(논의)에 쓴 숫자를 다시 계산한다.

최종 결과를 본 뒤에 추가한 탐색적 분석이며 RQ1의 판정에는 쓰지 않는다.
동결한 실험 코드(heurishift2/)와 본실험 결과(results/plan2/main/)는 읽기만 한다.

    .venv\\Scripts\\python analysis/discussion.py
"""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from heurishift2 import config as C, data, kernel
from heurishift2.formula import loss, parse

MAIN = C.RESULTS/"main"
OUT = C.RESULTS/"discussion.json"


def overestimates(x, y):
    """λ마다 고른 식이 학습 상태에서 실제보다 가장 크게 어림한 오차. w를 곱하기 전의 값이다."""
    chosen, out = data.read_json(MAIN/"selected.json")["groups"], {}
    for penalty in C.PENALTIES:
        for method in ("SR", "LIN"):
            s = chosen[f"{method}_lambda{penalty}"]
            h = parse(s["equation"])(x)
            assert np.isclose(loss(h, y, penalty), s["train_loss"])
            error = np.maximum(h, 0)-y
            out[f"{method}_lambda{penalty}"] = dict(
                equation=s["equation"], weight=s["weight"]/100,
                max_overestimate=float(error.max()),
                share_over_by_more_than_1=float((error > 1).mean()))
    return out


def weight_ranks():
    """후보마다 품질 조건을 지키는 가장 좋은 w를 정하고, 그 w와 탐색량, 손실의 순위 상관을 구한다."""
    allowed, best = C.SELECT_FAILURES[0], {}
    for r in data.read_csv(MAIN/"w_curve.csv"):
        if int(r["failures"]) <= allowed:
            i, pair = int(r["candidate"]), (float(r["geomean_expanded"]), float(r["w"]))
            best[i] = min(best.get(i, pair), pair)
    losses = {int(r["candidate"]): float(r["train_loss"])
              for r in data.read_csv(MAIN/"candidates.csv")}
    groups, out = data.read_json(MAIN/"groups.json"), {}
    for penalty in C.PENALTIES:
        for method in ("SR", "LIN"):
            name = f"{method}_lambda{penalty}"
            members = [i for i in groups[name] if i in best]
            expanded, weights = zip(*(best[i] for i in members))
            loss_values = [losses[i] for i in members]
            out[name] = dict(candidates=len(members),
                             weight_vs_search=float(spearmanr(weights, expanded).statistic),
                             loss_vs_weight=float(spearmanr(loss_values, weights).statistic),
                             loss_vs_search=float(spearmanr(loss_values, expanded).statistic))
    return out


def input_limit(x, y, ids):
    """다섯 입력값만 쓰는 식이 λ = 1에서 얻을 수 있는 가장 작은 손실과 H4의 손실.

    입력값이 모두 같은 상태에는 어떤 식이든 같은 값을 낸다. 제곱 오차의 평균은 그 값이
    묶음의 평균일 때 가장 작으므로, 묶음 평균의 손실보다 작은 손실은 나올 수 없다."""
    _, group = np.unique(x, axis=0, return_inverse=True)
    group = group.ravel()
    mean = np.bincount(group, y)/np.bincount(group)

    h4 = np.empty(len(y))
    problems = {p.seed: p for p in data.training_problems()}
    for seed in np.unique(ids[:, 0]):
        rows = np.flatnonzero(ids[:, 0] == seed)
        cars, keys = problems[int(seed)].array, ids[rows, 1].copy()
        assert (kernel.state_features(cars, keys) == x[rows]).all()
        h4[rows] = kernel.expert_values(cars, keys, kernel.H4)

    low, high = np.full(len(mean), np.inf), np.full(len(mean), -np.inf)
    np.minimum.at(low, group, h4)
    np.maximum.at(high, group, h4)
    return dict(states=len(y), distinct_inputs=len(mean),
                smallest_possible_loss=loss(mean[group], y, 1), h4_loss=loss(h4, y, 1),
                share_of_states_where_h4_differs_for_equal_inputs=float(
                    (high > low)[group].mean()))


def main():
    x, y, ids = data.training_rows()
    result = dict(overestimates=overestimates(x, y), weight_ranks=weight_ranks(),
                  input_limit=input_limit(x, y, ids))
    data.write_json(OUT, result)
    for name, r in result["overestimates"].items():
        print(f"{name:13} w = {r['weight']:.2f}  가장 크게 어림한 오차 {r['max_overestimate']:.2f}회")
    for name, r in result["weight_ranks"].items():
        print(f"{name:13} 순위 상관계수  w와 탐색량 {r['weight_vs_search']:.3f}  "
              f"손실과 w {r['loss_vs_weight']:.3f}  손실과 탐색량 {r['loss_vs_search']:.3f}")
    r = result["input_limit"]
    print(f"다섯 입력값으로 얻을 수 있는 가장 작은 손실 {r['smallest_possible_loss']:.3f}, "
          f"H4의 손실 {r['h4_loss']:.3f}")


if __name__ == "__main__":
    main()
