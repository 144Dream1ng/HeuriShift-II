from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from heurishift2 import config as C
from heurishift2.data import build


@pytest.fixture(scope="session")
def components():
    """Small puzzles from seeds of the first study, so no new problem is created here."""
    found = [build(seed, C.BASE_LENGTHS) for seed in range(630000, 630040)]
    return [p for p, _ in found if p.max_distance >= 2 and p.states < 6000][:12]
