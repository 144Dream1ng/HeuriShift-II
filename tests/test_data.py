"""Agreement with the pinned first study. Skipped until its checkout exists."""
import json

import h5py
import numpy as np
import pytest

from heurishift2 import config as C
from heurishift2 import data, kernel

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
    assert len(first) == 5
    assert all(p.max_distance == p.distance >= C.MIN_MAX_DISTANCE == 4 for p in first)
    known = {first[0].identity, first[2].identity}
    second, log = data.generate_split("select", known, jobs=2, chunk=10)
    assert log["duplicates"] == [first[0].seed, first[2].seed]
    assert not {first[0].identity, first[2].identity} & {p.identity for p in second}


def test_problem_files_round_trip(tmp_path, components):
    data.save_problems(tmp_path/"p.csv", components)
    assert data.load_problems(tmp_path/"p.csv") == components


def test_rehearsal_rows():
    x, y, ids = data.rehearsal_rows()
    assert x.shape == (152756, 5) and len(np.unique(ids[:, 0])) == 698 and y.min() == 1


def test_sampled_states(components):
    for p in components:
        keys, dist = data.label(p.array, p.key)
        x, y, ids = data._sample(p)
        assert len(y) == min(C.TRAIN_STATES, (dist > 0).sum()) == len(np.unique(ids[:, 1]))
        assert set(ids[:, 0]) == {p.seed}
        assert np.array_equal(dist[np.searchsorted(keys, ids[:, 1])], y) and y.min() == 1
        assert np.array_equal(x, kernel.state_features(p.array, ids[:, 1]))
        assert all(np.array_equal(a, b) for a, b in zip((x, y, ids), data._sample(p)))


# ---- the stored training data ----

stored = pytest.mark.skipif(not (C.TRAINING/"rows.npz").exists(), reason="run 'dataset' first")


@stored
def test_training_rows_are_the_ones_in_the_plan():
    x, y, ids = data.training_rows()                        # also checks the hash
    problems = data.training_problems()
    assert x.shape == (C.TRAIN_ROWS, 5) and len(problems) == C.TRAIN[0] == 4000
    assert list(dict.fromkeys(ids[:, 0].tolist())) == [p.seed for p in problems]
    assert len(np.unique(ids, axis=0)) == len(ids)
    assert min(p.distance for p in problems) == C.MIN_MAX_DISTANCE
    first = [data._sample(p) for p in problems[:20]]
    n = sum(len(v[1]) for v in first)
    for part, whole in zip(map(np.concatenate, zip(*first)), (x, y, ids)):
        assert np.array_equal(part, whole[:n])


@stored
def test_training_shares_no_component_with_the_first_study():
    ids = {p.identity for p in data.training_problems()}
    assert len(ids) == C.TRAIN[0] and not ids & data.volume1_identities()


@stored
def test_changed_training_rows_are_refused():
    x, y, ids = data.training_rows()
    y[0] += 1
    with pytest.raises(RuntimeError, match="differ"):
        data.check_training(x, y, ids)


def test_seed_ranges_do_not_meet():
    """Room for three generator seeds per accepted component; seed 6,009,953 was the last used."""
    ranges = sorted((first, first+3*n) for n, first, _ in (C.TRAIN, *C.SPLITS.values()))
    assert all(end <= start for (_, end), (start, _) in zip(ranges, ranges[1:]))
    rngs = [s for *_, s in (C.TRAIN, *C.SPLITS.values())]+[
        C.TRAIN_STATE_SEED, C.BOOTSTRAP_SEED, C.SEED_BOOTSTRAP_SEED, C.TIMING_SEED]
    assert len(set(rngs)) == len(rngs)
