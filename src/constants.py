"""Project-wide constants: data thresholds, era boundaries, Basketball-Reference URLs."""

from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Filesystem
# ----------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

# ----------------------------------------------------------------------------
# Basketball-Reference scraping
# ----------------------------------------------------------------------------
BBR_BASE_URL: str = "https://www.basketball-reference.com"

# Basketball-Reference asks bots to keep traffic light. We use 3 s minimum
# between requests and exponential backoff on HTTP 429.
RATE_LIMIT_SECONDS: float = 3.0
MAX_RETRIES: int = 5
BACKOFF_BASE_SECONDS: float = 6.0

# Reasonable browser-like UA. We do not spoof to hide; we identify as a
# research scraper.
USER_AGENT: str = (
    "hodge-goat/0.1 (academic research; "
    "https://github.com/csw-research/hodge-goat; contact via GitHub issues)"
)
REQUEST_TIMEOUT_SECONDS: float = 30.0

# ----------------------------------------------------------------------------
# Season range
# ----------------------------------------------------------------------------
# Basketball-Reference uses the ending year of each season; the BAA's first
# season 1946-47 is labelled 1947. The current scrape range is fixed at
# construction time; CURRENT_SEASON_END is the most recent completed season.
FIRST_SEASON_END: int = 1947
CURRENT_SEASON_END: int = 2024  # 2023-24 is the most recent complete season

# ----------------------------------------------------------------------------
# Stat-era boundaries (BBR coverage in season-end-year terms)
# ----------------------------------------------------------------------------
STL_BLK_FIRST_SEASON: int = 1974   # STL, BLK start 1973-74
THREE_POINT_FIRST_SEASON: int = 1980   # 3P line introduced 1979-80
ADVANCED_FIRST_SEASON: int = 1974  # BPM, VORP backfilled to 1973-74

# ----------------------------------------------------------------------------
# Eligibility filter (PLAN.md section 1.1)
# ----------------------------------------------------------------------------
MIN_QUALIFYING_MINUTES_PER_SEASON: int = 1500
MIN_CAREER_MINUTES_FOR_QUARTILE: int = 6000
ELIGIBILITY_VORP_QUANTILE: float = 0.75  # post-1973-74
ELIGIBILITY_WS_QUANTILE: float = 0.75    # pre-1973-74 fallback
TARGET_ELIGIBLE_RANGE: tuple[int, int] = (200, 500)

# ----------------------------------------------------------------------------
# Graph construction
# ----------------------------------------------------------------------------
DEFAULT_PRIME_WINDOW_YEARS: int = 5
PRIME_WINDOW_ROBUSTNESS_YEARS: tuple[int, int, int] = (3, 5, 7)

# Stats used to build the per-season percentile differential (Sec 1.2-1.3).
# Single dominance stat: Hollinger's Player Efficiency Rating (PER), which
# Basketball-Reference computes for every season since 1951-52 with no
# missing-stat eras. PER absorbs scoring volume, scoring efficiency,
# rebounding, assists, steals, blocks, turnovers, and minutes into a single
# pace- and minutes-adjusted impact number; its raw-value ranking aligns
# with basketball consensus better than any multi-stat composite the
# article has tried. Earlier experiments with WS/48 alone, with WS as the
# single stat, and with a 0.5 WS + 0.3 TS% + 0.2 PTS/36 composite are
# recorded in the git history. The article's structural findings (I_H,
# dimension-disagreement, Tran's-theorem disagreement among methods) are
# robust across all of these choices; only the named top-25 changes.
PER_MIN_STATS: tuple[str, ...] = ()
RATE_STATS: tuple[str, ...] = ("PER",)
ALL_DOMINANCE_STATS: tuple[str, ...] = PER_MIN_STATS + RATE_STATS

# Stat weights: with a single dominance stat the weight is trivially 1.0.
# Kept as a dict so multi-stat experiments are a one-line edit away.
DOMINANCE_STAT_WEIGHTS: dict[str, float] = {"PER": 1.0}

# ----------------------------------------------------------------------------
# Random seed
# ----------------------------------------------------------------------------
RANDOM_SEED: int = 42
