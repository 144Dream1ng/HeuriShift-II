"""Agreement with the pinned first study. Skipped until its checkout exists."""
import json

import h5py
import numpy as np
import pytest

from heurishift2 import config as C
from heurishift2 import data

pytestmark = pytest.mark.skipif(not C.VOLUME1.exists(), reason="run 'verify' once to clone")


def test_generator_is_the_original():
    ours, theirs = (p.read_bytes().replace(b"\r\n", b"\n") for p in
                    (C.ROOT/"heurishift2/puzzle.py", C.VOLUME1/"puzzle.py"))
    assert ours == theirs


def test_components_match_the_archive():
    """Generation, component ID and all distances for 60 archived components."""
    base = data.volume1()
    records = {r["seed"]: r for r in data.read_json(base/"phase10/components.json")[:60]}
    with h5py.File(base/"phase10/states.h5") as f:
        for seed, r in records.items():
            p, farthest = data.build(seed, C.BASE_LENGTHS)
            assert p.identity == (data.car_tuple(r["cars"]), r["min_key"])
            assert (p.states, p.max_distance) == (r["states"], r["max_distance"])
            rows = f[str(seed)][:]
            keys, dist = data.label(p.array, p.key)
            assert np.array_equal(keys, rows["key"]) and np.array_equal(dist, rows["distance"])
            assert farthest == rows["key"][rows["distance"] == r["max_distance"]].tolist()


def test_external_components_match_the_archive():
    with (data.volume1()/"six/c26t4/seeds.jsonl").open(encoding="utf-8") as f:
        for r in list(map(json.loads, f))[:15]:
            p, _ = data.build(r["seed"], C.EXTERNAL_LENGTHS)
            assert p.identity == (data.car_tuple(r["cars"]), r["min_key"])
            assert sorted(c[2] for c in p.cars) == [2]*7+[3]*4


def test_generation_skips_known_and_easy_components(monkeypatch):
    """Uses archived seeds: the main seed ranges stay untouched before the freeze."""
    monkeypatch.setitem(C.SPLITS, "select", (5, 630000, 1))
    first, log = data.generate_split("select", set(), jobs=2, chunk=10)
    assert len(first) == 5 and all(p.max_distance == p.distance >= 2 for p in first)
    known = {first[0].identity, first[2].identity}
    second, log = data.generate_split("select", known, jobs=2, chunk=10)
    assert log["duplicates"] == [first[0].seed, first[2].seed]
    assert not {first[0].identity, first[2].identity} & {p.identity for p in second}


def test_problem_files_round_trip(tmp_path, components):
    data.save_problems(tmp_path/"p.csv", components)
    assert data.load_problems(tmp_path/"p.csv") == components


def test_training_rows():
    x, y, ids = data.training_rows()
    assert x.shape == (C.TRAIN_ROWS, 5) and len(np.unique(ids[:, 0])) == C.TRAIN_COMPONENTS
    assert y.min() == 1
