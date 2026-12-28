"""Checks against the first study and the archived rehearsal (section 8, first list)."""
import re

import numpy as np

from . import config as C
from . import data, linear, search

ARCHIVE = C.ROOT/"results"/"plan2"
OLD_LINEAR = {5: 4}                     # the archive numbers the vertical-vehicle count 5


def verify(jobs=4):
    new = data.training_hash(*data.training_rows())
    if data.training_hash(*data.generate_training(jobs)[2]) != new:
        raise SystemExit("학습 자료를 다시 만든 결과가 저장된 파일과 다릅니다.")
    x, y, ids = data.rehearsal_rows()
    fits = {(c["penalty"], tuple(map(int, re.findall(r"x(\d)", c["equation"])))): c
            for c in linear.candidates(x, y)}
    archive, worst = data.read_csv(ARCHIVE/"selection_rehearsal.csv"), 0.
    for r in archive:
        r["equation"] = r["formula_or_features"]
        if r["method"] == "LIN":
            subset = tuple(OLD_LINEAR.get(int(j), int(j)) for j in re.findall(r"\d+", r["equation"]))
            c = fits[int(r["penalty"]), subset]
            worst = max(worst, abs(c["train_loss"]-float(r["train_loss"])))
            r["equation"] = c["equation"]
    problems = data.rehearsal_problems("phase10")
    equations = list(dict.fromkeys(r["equation"] for r in archive))
    weights = sorted({round(float(r["w"])*100) for r in archive})
    runs = search.run(problems, equations, weights, jobs=jobs, progress="예행연습 재현")
    failures, score = runs.failed.sum(-1), np.exp(runs.log_expanded.mean(-1))
    average = runs.expanded.mean(-1)
    exact, different = 0, []
    for r in archive:
        i, k = equations.index(r["equation"]), weights.index(round(float(r["w"])*100))
        old = float(r["geomean_expanded"])
        same = failures[i, k] == int(r["optimal_failures"])
        if same and abs(score[i, k]-old) < 6e-5 \
                and abs(average[i, k]-float(r["mean_expanded"])) < 6e-5:
            exact += 1
        else:
            different.append(dict(equation=r["equation"], w=float(r["w"]),
                                  same_failures=bool(same), archived=old,
                                  reproduced=round(float(score[i, k]), 4)))
    # Ties between formulas with a logarithm depend on the last bit of the math library.
    ok = worst < 1e-6 and all(d["same_failures"] and "logabs1" in d["equation"]
                              and abs(d["reproduced"]/d["archived"]-1) < 1e-3 for d in different)
    report = dict(passed=ok, training_rows=C.TRAIN_ROWS, training_sha256=new,
                  rehearsal_training_rows=len(y),
                  rehearsal_training_sha256=data.training_hash(x, y, ids),
                  largest_linear_loss_difference=worst, rehearsal_searches=len(archive),
                  identical_rows=exact, different_rows=different,
                  max_expansions=int(runs.expanded.max()))
    data.write_json(C.RESULTS/"verification.json", report)
    print({k: v for k, v in report.items() if k != "different_rows"})
    if not ok:
        raise SystemExit("예행연습 재현에 실패했습니다.")
