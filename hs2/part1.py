"""1편 저장소(고정 커밋)에서 학습 자료, 예행연습 문제, 제외할 성분을 읽는다."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import (BASE_LENGTHS, MIN_MAX_DISTANCE, PART1_COMMIT, ROOT, TRAIN_COMPONENTS,
                     TRAIN_MIN_MAX_DISTANCE, TRAIN_PER_COMPONENT, TRAIN_RNG, TRAIN_ROWS)
from . import engine

# 고정 커밋에서 그대로 복사한 파일이다. 생성기와, 엔진을 검증할 기준 구현으로 쓴다.
VENDOR = ROOT / "vendor" / "heurishift1"
sys.path.insert(0, str(VENDOR))
import puzzle  # noqa: E402

COMMIT_URL = "https://github.com/144Dream1ng/HeuriShift"


def root():
    folder = Path(os.environ.get("HEURISHIFT1", ROOT / "external" / "HeuriShift"))
    if not (folder / ".git").exists():
        raise SystemExit(f"1편 저장소가 없다: {folder}\n"
                         "python -m hs2 fetch 를 실행하거나 HEURISHIFT1에 경로를 지정한다.")
    head, dirty = (subprocess.run(["git", "-C", str(folder), *args], check=True, text=True,
                                  capture_output=True).stdout.strip()
                   for args in (["rev-parse", "HEAD"], ["status", "--porcelain", "-uno"]))
    if head != PART1_COMMIT or dirty:
        raise SystemExit(f"1편 저장소가 고정 커밋 {PART1_COMMIT[:7]} 그대로가 아니다.")
    return folder


def fetch():
    folder = ROOT / "external" / "HeuriShift"
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", COMMIT_URL, str(folder)],
                       check=True)
        subprocess.run(["git", "-C", str(folder), "-c", "advice.detachedHead=false",
                        "checkout", PART1_COMMIT], check=True)
    return root()


def cars_of(record):
    return tuple((c["axis"], c["lane"], c["length"]) for c in record["cars"])


def identity(cars, min_key):
    """1편 component_id와 같은 정보. 6x6만 다루므로 보드 크기는 뺀다."""
    return tuple(cars), int(min_key)


def known_components():
    """1편에서 만든 6x6 성분 전부. 보정용, 차량 구성 비교, 자료 집합, Phase 10."""
    base = root() / "results"
    known = {}
    logs = sorted([*base.glob("six/*/seeds.jsonl"), *base.glob("phase2/*/seeds.jsonl")])
    for path in logs:
        with path.open(encoding="utf8") as stream:
            for record in map(json.loads, stream):
                known.setdefault(identity(cars_of(record), record["min_key"]), record["seed"])
    for seed in range(600000, 600010):      # extend_phase2.previous의 보정용 시드
        board, start, _ = puzzle.generate(seed, 6, BASE_LENGTHS)
        cars = tuple((c.axis, c.lane, c.length) for c in board.cars)
        keys, _ = engine.component(engine.cars_array(cars), start)
        known.setdefault(identity(cars, keys[0]), seed)
    for record in json.loads((base / "phase10/components.json").read_text()):
        known.setdefault(identity(cars_of(record), record["min_key"]), record["seed"])
    return known


def training():
    """698성분에서 뽑은 (특징 5열, 최단거리, 성분 시드, 상태 키)."""
    import h5py
    rng = np.random.default_rng(TRAIN_RNG)
    x, y, seeds, keys = [], [], [], []
    with h5py.File(root() / "results/dataset_v1/rush6.h5") as f:
        for name in sorted(f["train"], key=int):
            ds = f["train"][name]
            data = ds[:]
            if data["distance"].max() < TRAIN_MIN_MAX_DISTANCE:
                continue
            unsolved = np.flatnonzero(data["distance"])
            rows = data[rng.choice(unsolved, min(TRAIN_PER_COMPONENT, len(unsolved)),
                                   replace=False)]
            cars = engine.cars_array(cars_of(json.loads(ds.attrs["metadata"])))
            x.append(engine.features(cars, rows["key"])[:, :5])
            y.append(rows["distance"])
            seeds.append(np.full(len(rows), int(name)))
            keys.append(rows["key"])
    if len(x) != TRAIN_COMPONENTS or sum(map(len, x)) != TRAIN_ROWS:
        raise AssertionError(f"학습 자료 크기가 계획서와 다르다: {len(x)}, {sum(map(len, x))}")
    return (np.concatenate(x), np.concatenate(y).astype(float),
            np.concatenate(seeds).astype(np.int64), np.concatenate(keys).astype(np.int64))


def phase10_problems():
    """7절 예행연습의 678문제. 최대 거리 패널의 출발점을 그대로 쓴다."""
    records = json.loads((root() / "results/phase10/components.json").read_text())
    records = sorted((r for r in records if r["max_distance"] >= MIN_MAX_DISTANCE),
                     key=lambda r: r["seed"])
    starts = [next(s for s in r["starts"] if s["panel"] == "max") for r in records]
    return engine.Problems(np.array([r["seed"] for r in records]),
                           np.stack([engine.cars_array(cars_of(r)) for r in records]),
                           np.array([s["key"] for s in starts], np.uint64),
                           np.array([s["distance"] for s in starts], np.int32))
