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
# WS/48 (Win Shares per 48 minutes) is the single impact metric available
# in every season since 1946-47, the only one BBR backfills end to end.
# A multi-stat average over PTS/TRB/AST percentiles biases the ranking
# toward offensive volume: Bill Russell, the era-dominant defender, drops
# far below his historical stature because his per-minute scoring percentile
# was always low even though his impact percentile was the highest in his era.
# Restricting the dominance signal to WS/48 anchors the construction in a
# recognized impact measurement, available since 1946-47 with no missing-stat
# eras to mask. The article acknowledges the trade-off explicitly.
PER_MIN_STATS: tuple[str, ...] = ("PTS",)
RATE_STATS: tuple[str, ...] = ("WS", "TS_pct")
ALL_DOMINANCE_STATS: tuple[str, ...] = PER_MIN_STATS + RATE_STATS

# Stat weights in the multi-stat dominance edge: a player's edge weight against
# another is the weighted mean over these stats of the per-season z-score-
# percentile differential. WS (Win Shares, era-stable impact measure) carries
# the most weight; True Shooting Percentage rewards offensive efficiency at all
# eras; per-36 scoring captures volume. The weights are normalized to sum to 1.
DOMINANCE_STAT_WEIGHTS: dict[str, float] = {
    "WS": 0.5,
    "TS_pct": 0.3,
    "PTS": 0.2,
}

# ----------------------------------------------------------------------------
# Random seed
# ----------------------------------------------------------------------------
RANDOM_SEED: int = 42
