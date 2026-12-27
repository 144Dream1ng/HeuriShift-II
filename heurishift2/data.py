"""Training rows, problem sets and the exclusion list (section 3)."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, astuple, dataclass
from hashlib import sha256
import json
from random import Random
import subprocess

import h5py
import numpy as np

from . import config as C
from . import kernel
from .puzzle import generate


@dataclass(frozen=True)
class Problem:
    seed: int               # generator seed of the component
    cars: tuple             # ((axis 0=H 1=V, lane, length), ...), target first
    min_key: int            # smallest state key; with cars, the component ID
    states: int
    max_distance: int
    key: int                # start state
    distance: int           # exact distance of the start state

    @property
    def identity(self):
        return self.cars, self.min_key

    @property
    def array(self):
        return np.array(self.cars, np.int64)


def car_tuple(cars):
    """From the first study's metadata or from Board.cars."""
    rows = [c if isinstance(c, dict) else asdict(c) for c in cars]
    return tuple((int(c["axis"] == "V"), c["lane"], c["length"]) for c in rows)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def text_digest(path):
    """Independent of git's line-ending conversion."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8",
                    newline="\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---- first study -------------------------------------------------------------------------

def volume1():
    """The pinned checkout of the first study. Cloned on first use."""
    if not C.VOLUME1.exists():
        C.VOLUME1.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", C.VOLUME1_URL, str(C.VOLUME1)], check=True)
        subprocess.run(["git", "-C", str(C.VOLUME1), "checkout", "--quiet", C.VOLUME1_COMMIT],
                       check=True)
    head = subprocess.run(["git", "-C", str(C.VOLUME1), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != C.VOLUME1_COMMIT:
        raise RuntimeError(f"{C.VOLUME1} is at {head}, expected {C.VOLUME1_COMMIT}")
    data = C.VOLUME1/"results/dataset_v1"
    if digest(data/"rush6.h5") != read_json(data/"summary.json")["sha256"]:
        raise RuntimeError("rush6.h5 does not match its recorded hash")
    return C.VOLUME1/"results"


def training_rows():
    """698 components, at most 256 unsolved states each, one rng in seed order."""
    rng = np.random.default_rng(C.TRAIN_SEED)
    x, y, ids = [], [], []
    with h5py.File(volume1()/"dataset_v1/rush6.h5") as f:
        group = f["train"]
        for seed in sorted(group, key=int):
            rows = group[seed][:]
            rows = rows[rows["distance"] > 0]
            if not len(rows):
                continue
            # Small components also draw from the rng: this reproduces the rehearsal sample.
            rows = rows[rng.choice(len(rows), min(len(rows), C.TRAIN_PER_COMPONENT),
                                   replace=False)]
            cars = car_tuple(json.loads(group[seed].attrs["metadata"])["cars"])
            x.append(kernel.state_features(np.array(cars, np.int64),
                                           rows["key"].astype(np.int64)))
            y.append(rows["distance"].astype(float))
            ids.append(np.column_stack([np.full(len(rows), int(seed)), rows["key"]]))
    if (len(x), sum(map(len, y))) != (C.TRAIN_COMPONENTS, C.TRAIN_ROWS):
        raise RuntimeError(f"unexpected training size {len(x)}, {sum(map(len, y))}")
    return np.concatenate(x), np.concatenate(y), np.concatenate(ids).astype(np.int64)


def training_hash(x, y, ids):
    h = sha256()
    for a, kind in ((ids, "<i8"), (x, "<f8"), (y, "<f8")):
        h.update(np.ascontiguousarray(a, dtype=kind).tobytes())
    return h.hexdigest()


def volume1_identities():
    """Component IDs of every 6x6 component the first study generated, including rejects."""
    base = volume1()
    known = set()
    for path in [*base.glob("phase2/*/seeds.jsonl"), *base.glob("six/*/seeds.jsonl")]:
        with path.open(encoding="utf-8") as f:
            known.update((car_tuple(r["cars"]), r["min_key"]) for r in map(json.loads, f))
    for r in read_json(base/"phase10/components.json"):
        known.add((car_tuple(r["cars"]), r["min_key"]))
    for seed in range(600000, 600010):                      # calibration run, never archived
        known.add(build(seed, C.BASE_LENGTHS)[0].identity)
    return known


# ---- components --------------------------------------------------------------------------

def label(cars, key):
    """Sorted keys and exact distances of the component around a state."""
    bits = 15
    while True:
        keys, dist = kernel.component(cars, key, bits)
        if len(keys):
            order = np.argsort(keys)
            return keys[order], dist[order]
        bits += 2


def build(seed, lengths):
    """Component of one generator seed, plus the sorted keys at maximum distance."""
    board, start, _ = generate(seed, C.N, lengths)
    cars = car_tuple(board.cars)
    keys, dist = label(np.array(cars, np.int64), start)
    far = int(dist.max())
    farthest = keys[dist == far].tolist()
    return Problem(seed, cars, int(keys[0]), len(keys), far, farthest[0], far), farthest


def _build(args):
    return build(*args)


def generate_split(name, known, jobs=4, target=None, chunk=200):
    """Accept unseen components in seed order until the target count. Adds to known."""
    count, seed, sampling = C.SPLITS[name]
    count = target or count
    lengths = C.EXTERNAL_LENGTHS if name == "external" else C.BASE_LENGTHS
    rng = Random(sampling)
    problems, log = [], dict(first_seed=seed, too_easy=0, duplicates=[])
    with ProcessPoolExecutor(jobs) as pool:
        while len(problems) < count:
            batch = pool.map(_build, [(s, lengths) for s in range(seed, seed+chunk)],
                             chunksize=10)
            for p, farthest in batch:
                if len(problems) == count:
                    break
                log["last_seed"] = p.seed
                if p.max_distance < C.MIN_MAX_DISTANCE:
                    log["too_easy"] += 1
                elif p.identity in known:
                    log["duplicates"].append(p.seed)
                else:
                    known.add(p.identity)
                    problems.append(Problem(*astuple(p)[:5], rng.choice(farthest), p.distance))
            seed += chunk
            print(f"{name}: {len(problems)}/{count}", flush=True)
    return problems, log


def save_problems(path, problems):
    write_csv(path, [{**asdict(p), "cars": json.dumps(p.cars, separators=(",", ":"))}
                     for p in problems])


def load_problems(path):
    return [Problem(**{k: tuple(map(tuple, json.loads(v))) if k == "cars" else int(v)
                       for k, v in r.items()}) for r in read_csv(path)]


def rehearsal_problems(source):
    """Problems of the first study: 'phase10', 'train', 'held_out' or 'external'.

    phase10 keeps the original start (smallest farthest key). Used for testing only."""
    base, out = volume1(), []
    if source == "phase10":
        for r in read_json(base/"phase10/components.json"):
            if r["max_distance"] >= C.MIN_MAX_DISTANCE:
                start = r["starts"][0]
                out.append(Problem(r["seed"], car_tuple(r["cars"]), r["min_key"], r["states"],
                                   r["max_distance"], start["key"], start["distance"]))
        return out
    path, groups = {"train": ("dataset_v1/rush6.h5", ["train"]),
                    "held_out": ("dataset_v1/rush6.h5", ["validation", "test"]),
                    "external": ("six/c26t4/states.h5", ["/"])}[source]
    with h5py.File(base/path) as f:
        for group in groups:
            for seed in f[group]:
                ds = f[group][seed]
                rows, meta = ds[:], json.loads(ds.attrs["metadata"])
                far = int(rows["distance"].max())
                if far >= C.MIN_MAX_DISTANCE:
                    out.append(Problem(int(seed), car_tuple(meta["cars"]),
                                       int(rows["key"].min()), len(rows), far,
                                       int(rows["key"][rows["distance"].argmax()]), far))
    return sorted(out, key=lambda p: p.seed)
