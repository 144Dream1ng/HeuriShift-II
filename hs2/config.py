"""PLAN_HEURISHIFT2.md의 상수. 동결 뒤에는 바꾸지 않는다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "PLAN_HEURISHIFT2.md"
PART1_COMMIT = "038168fe043dd2c2b420f3b4cfdfc2d17b2f5dbb"

# 3절 · 자료
BASE_LENGTHS = (3, 3) + (2,) * 9        # 목표 차량 제외, 1편 puzzle.generate의 인자
EXTERNAL_LENGTHS = (3,) * 4 + (2,) * 6
SPLITS = {                              # 이름: (성분 수, 생성 시드 시작, 출발점 난수, 차량 구성)
    "selection": (2000, 2_000_000, 9100001, BASE_LENGTHS),
    "quality": (2000, 3_000_000, 9100002, BASE_LENGTHS),
    "final": (8000, 4_000_000, 9100003, BASE_LENGTHS),
    "external": (1000, 5_000_000, 9100004, EXTERNAL_LENGTHS),
}
MIN_MAX_DISTANCE = 2                    # 새 문제와 Phase 10 예행연습
# 계획서 문구는 학습 성분도 '2 이상'이지만 698성분, 152,756행은 1 이상일 때 나온다.
TRAIN_MIN_MAX_DISTANCE = 1
TRAIN_COMPONENTS, TRAIN_ROWS = 698, 152_756
TRAIN_PER_COMPONENT, TRAIN_RNG = 256, 3

# 4절 · 수식 후보
INPUTS = ("출구까지 거리", "직접 방해 차량 수", "H3 - 직접 방해", "변위 합", "세로 차량 수")
MAX_COMPLEXITY = 13
PENALTIES = (1, 10)
SR_SEEDS = tuple(range(201, 211))
SR_PER_PENALTY = 25
DUPLICATE_RMS = 0.01
BUDGET_SEEDS = tuple(range(101, 106))
BUDGETS = (30_000, 100_000, 300_000)
FALLBACK_BUDGET = 1_000_000
PLATEAU = 0.01

# 5절 · 탐색과 선택. w는 부동소수점 누적 오차를 피하려고 100배 한 정수로 다룬다.
EXPANSION_LIMIT = 1_000_000
W_GRID = tuple(range(10, 101, 5)) + (125, 150, 175, 200)
SELECTION_RATE = 0.997
QUALITY_STEP, QUALITY_RETRIES = 5, 3

# 2절 · 주 판정
QUALITY_BOUND, QUALITY_ALPHA = 0.99, 0.025
RATIO = 0.9
BOOTSTRAP_REPS, BOOTSTRAP_RNG = 20_000, 9100005

# 계획서에 값이 없어 코드에서 정한 것. README의 '동결 전에 확인할 해석' 참고.
SEED_BOOTSTRAP_RNG = 9100006
TIMING_RNG = 9100007
TIMING_REPS = 5
