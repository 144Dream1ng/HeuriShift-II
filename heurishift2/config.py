"""Every number fixed by PLAN_HEURISHIFT2.md. Section numbers refer to that file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT/"PLAN_HEURISHIFT2.md"
RESULTS = ROOT/"results"/"plan2"
WORK = ROOT/"work"                      # large or machine-local files, not committed
VOLUME1 = ROOT/"external"/"HeuriShift"
VOLUME1_URL = "https://github.com/144Dream1ng/HeuriShift.git"
VOLUME1_COMMIT = "038168fe043dd2c2b420f3b4cfdfc2d17b2f5dbb"

# Section 3: data
N = 6
BASE_LENGTHS = [3]*2 + [2]*9            # target (length 2) is added by the generator
EXTERNAL_LENGTHS = [3]*4 + [2]*6
TRAIN_COMPONENTS, TRAIN_ROWS = 698, 152756
TRAIN_PER_COMPONENT, TRAIN_SEED = 256, 3
MIN_MAX_DISTANCE = 2
SPLITS = {                              # name: (components, first seed, start-sampling seed)
    "select": (2000, 2_000_000, 9100001),
    "quality": (2000, 3_000_000, 9100002),
    "final": (8000, 4_000_000, 9100003),
    "external": (1000, 5_000_000, 9100004),
}

# Section 4: candidates
FEATURES = ("exit_distance", "direct_blockers", "h3_minus_direct", "clear_displacement",
            "vertical_vehicles")
MAX_COMPLEXITY = 13
PENALTIES = (1, 10)
SR_SEEDS = tuple(range(201, 211))
SR_KEEP = 25
SR_DUPLICATE_RMS = 0.01
BUDGET_SEEDS = tuple(range(101, 106))
BUDGETS = (100_000, 300_000, 1_000_000)
BUDGET_FALLBACK = 3_000_000
BUDGET_PLATEAU = 0.01

# Section 5: search and selection. Weights are stored in hundredths to keep them exact.
GRID = tuple(range(10, 101, 5)) + (125, 150, 175, 200)
EXPANSION_LIMIT = 1_000_000
SELECT_FAILURES = (6, 2000)             # at most 0.3 % of the selection problems
QUALITY_FAILURES = 11                   # of 2,000
QUALITY_STEP, QUALITY_RETRIES = 5, 3    # lower w by 0.05 at most three times

# Section 2: decision
QUALITY_TARGET, QUALITY_ALPHA = 0.99, 0.025
FINAL_FAILURES = 62                     # of 8,000
MARGIN = 0.9
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 9100005, 20_000

# Not fixed by the plan yet. Listed in README.md; settle these before freezing.
SEED_BOOTSTRAP_SEED = 9100006           # section 6, joint component and SR-seed resampling
TIMING_SEED, TIMING_REPEATS = 9100007, 5
