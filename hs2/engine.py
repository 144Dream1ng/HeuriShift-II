"""engine.c를 빌드하고 부른다. 상태 키, 차량 순서는 1편 puzzle.Board와 같다."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .config import EXPANSION_LIMIT
from .formula import FEATURE_COUNT, compile_program

SOURCE = Path(__file__).with_name("engine.c")
JOBS = os.cpu_count() or 1
LIMIT, MEMORY, NONFINITE, UNSOLVED, INPUT = -1, -2, -3, -4, -5


def _compiler():
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name):
            return [name]
    return [sys.executable, "-m", "ziglang", "cc"]      # 1편의 Windows 빌드와 같은 방법


@lru_cache(maxsize=1)
def _lib():
    folder = SOURCE.parent / "_build"
    digest = sha256(SOURCE.read_bytes()).hexdigest()[:12]
    target = folder / f"engine-{digest}{'.dll' if sys.platform == 'win32' else '.so'}"
    if not target.exists():
        folder.mkdir(exist_ok=True)
        partial = target.with_name(f"{os.getpid()}-{target.name}")
        flags = ["-std=c11", "-O2", "-shared", "-ffp-contract=off"]
        if sys.platform != "win32":
            flags += ["-fPIC", "-fvisibility=hidden"]
        subprocess.run([*_compiler(), *flags, str(SOURCE), "-o", str(partial),
                        *([] if sys.platform == "win32" else ["-lm"])], check=True)
        partial.replace(target)
    lib = ct.CDLL(str(target))
    lib.hs_eval.restype = lib.hs_free.restype = None
    return lib


def _p(array, kind=ct.c_void_p):
    return array.ctypes.data_as(kind)


def _program(text):
    code, value, uses = compile_program(text)
    return _p(code), _p(value), ct.c_int(len(code)), ct.c_int(uses)


def cars_array(cars):
    """1편 Vehicle 또는 (axis, lane, length)의 목록을 엔진 배열로 바꾼다."""
    rows = [(c.axis, c.lane, c.length) if hasattr(c, "axis") else c for c in cars]
    return np.array([(axis == "V", lane, length) for axis, lane, length in rows], np.uint8)


@dataclass(frozen=True)
class Problems:
    """차량 수가 같은 문제 묶음. cars는 (문제, 차량, 3) 배열이다."""
    seed: np.ndarray
    cars: np.ndarray
    start: np.ndarray
    distance: np.ndarray

    def __len__(self):
        return len(self.seed)

    def __getitem__(self, index):
        return Problems(self.seed[index], self.cars[index], self.start[index], self.distance[index])


@dataclass(frozen=True)
class Runs:
    """(문제, w) 배열. cost가 음수면 끝나지 않은 탐색이다."""
    cost: np.ndarray
    expanded: np.ndarray
    ns: np.ndarray
    distance: np.ndarray

    @property
    def unfinished(self):
        return self.cost < 0

    @property
    def failed(self):
        """최단해를 찾지 못한 탐색. 끝나지 않은 탐색도 품질 실패다(6절)."""
        return self.cost != self.distance[:, None]


def solve(problems, formula, weights, fifo=False, rounded=False, limit=EXPANSION_LIMIT, jobs=JOBS):
    """weights는 w의 100배인 정수 목록이다."""
    lib = _lib()
    w = np.array([x / 100 for x in weights], np.float64)
    shape = len(problems), len(w)
    cost, expanded = np.empty(shape, np.int32), np.empty(shape, np.uint32)
    ns = np.empty(shape, np.uint64)
    cars = np.ascontiguousarray(problems.cars, np.uint8)
    start = np.ascontiguousarray(problems.start, np.uint64)
    program = _program(formula)

    def work(begin, end):
        part = slice(begin, end)
        code = lib.hs_solve(cars.shape[1], end - begin, _p(cars[part]), _p(start[part]), *program,
                            _p(w), len(w), int(fifo), int(rounded), ct.c_uint32(limit),
                            _p(cost[part]), _p(expanded[part]), _p(ns[part]))
        if code:
            raise ValueError("잘못된 보드 또는 상태 키")

    size = len(problems) if jobs == 1 else max(1, len(problems) // (8 * jobs))
    begins = range(0, len(problems), size)
    with ThreadPoolExecutor(jobs) as pool:      # ctypes 호출 동안 GIL이 풀린다.
        list(pool.map(work, begins, (min(b + size, len(problems)) for b in begins)))
    if (cost == UNSOLVED).any():
        raise ValueError("목표에 닿을 수 없는 문제")
    if ((cost >= 0) & (cost < problems.distance[:, None])).any():
        raise AssertionError("BFS 최단거리보다 짧은 해")
    return Runs(cost, expanded, ns, problems.distance)


def solve_path(cars, start, formula, weight, fifo=False, rounded=False, limit=EXPANSION_LIMIT):
    """검증용. (경로, 확장 수)를 돌려준다."""
    cars = np.ascontiguousarray(cars, np.uint8)
    path, expanded = np.zeros(4096, np.uint64), ct.c_uint32()
    cost = _lib().hs_path(len(cars), _p(cars), ct.c_uint64(int(start)), *_program(formula),
                          ct.c_double(weight / 100), int(fifo), int(rounded), ct.c_uint32(limit),
                          ct.byref(expanded), _p(path), len(path))
    if cost < 0:
        return None, expanded.value
    return path[:cost + 1].tolist(), expanded.value


def features(cars, keys):
    """x0~x5를 열로 갖는 배열. x5는 H4다."""
    cars = np.ascontiguousarray(cars, np.uint8)
    keys = np.ascontiguousarray(keys, np.uint64)
    out = np.empty((len(keys), FEATURE_COUNT))
    if _lib().hs_features(len(cars), _p(cars), _p(keys), len(keys), _p(out)):
        raise ValueError("잘못된 보드 또는 상태 키")
    return out


def evaluate(formula, x):
    """자르기 전 원래 출력. 계산 중 유한하지 않은 값이 나온 행은 NaN이다."""
    x = np.ascontiguousarray(x, np.float64)
    if compile_program(formula)[2] >> x.shape[1]:
        raise ValueError("입력 열이 모자란다")
    out = np.empty(len(x))
    code, value, length, _ = _program(formula)
    _lib().hs_eval(code, value, length, _p(x), x.shape[1], len(x), _p(out))
    return out


def component(cars, start):
    """(오름차순 상태 키, 최단거리). 거리는 모든 목표 상태에서 시작한 역방향 BFS다."""
    lib = _lib()
    cars = np.ascontiguousarray(cars, np.uint8)
    keys, distance = ct.POINTER(ct.c_uint64)(), ct.POINTER(ct.c_uint32)()
    count = lib.hs_component(len(cars), _p(cars), ct.c_uint64(int(start)),
                             ct.byref(keys), ct.byref(distance))
    if count < 0:
        raise ValueError(f"성분 열거 실패: {count}")
    try:
        k = np.ctypeslib.as_array(keys, (count,)).copy()
        d = np.ctypeslib.as_array(distance, (count,)).copy()
    finally:
        lib.hs_free(keys)
        lib.hs_free(distance)
    order = np.argsort(k)
    return k[order], d[order].astype(np.int32)
