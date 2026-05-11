"""Spot-check three known seasons against known facts.

This is a sanity script, not part of the analysis pipeline. It scrapes
1986-87, 2001-02, and 2015-16 totals + advanced and asserts a handful of
named-player facts that we can read off Basketball-Reference by eye.

Run: python -m scripts.validate_scrape
"""

from __future__ import annotations

import logging
import sys

import pandas as pd

from src.scrape import Scraper, fetch_season


# Each check: (season_end, player_id, column, expected_value, abs_tol)
# Numbers below are pulled from Basketball-Reference player pages.
CHECKS: list[tuple[int, str, str, float, float]] = [
    # Michael Jordan, 1986-87, 82 games, 3041 minutes, 37.1 PPG, 8.3 RPG.
    (1987, "jordami01", "G", 82, 0),
    (1987, "jordami01", "MP", 3281, 1),    # totals MP (not per-game)
    (1987, "jordami01", "PTS", 3041, 1),
    # Shaquille O'Neal, 2001-02 totals, 67 games, 3206 PTS, advanced WS ~13.0.
    (2002, "onealsh01", "G", 67, 0),
    (2002, "onealsh01", "PTS", 1822, 5),   # SHAQ scored 1822 in 67 games in 01-02
    # Stephen Curry, 2015-16 (unanimous MVP), 79 games, 2375 PTS, 402 3PM.
    (2016, "curryst01", "G", 79, 0),
    (2016, "curryst01", "PTS", 2375, 1),
    (2016, "curryst01", "3P", 402, 1),
]


def _value(df: pd.DataFrame, player_id: str, column: str) -> float | None:
    sub = df[df["player_id"] == player_id]
    if sub.empty:
        return None
    # When a player was traded mid-season, BBR emits multiple rows: per-team
    # rows and a combined-season row labelled "NTM" (e.g., "2TM", "3TM"). We
    # want the combined row when it exists, else the single row.
    tm = sub["Tm"].astype(str)
    is_combined = tm.str.fullmatch(r"\dTM") | (tm == "TOT")
    if is_combined.any():
        sub = sub[is_combined]
    if column not in sub.columns:
        return None
    val = sub.iloc[0][column]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scraper = Scraper()
    by_season: dict[int, pd.DataFrame] = {}
    seasons_needed = sorted({s for s, *_ in CHECKS})
    for season in seasons_needed:
        print(f"[scrape] season {season}")
        by_season[season] = fetch_season(scraper, season)
        print(f"[scrape]   -> {len(by_season[season])} rows")

    print()
    print("Validation:")
    failed = 0
    for season, player_id, column, expected, tol in CHECKS:
        df = by_season[season]
        got = _value(df, player_id, column)
        if got is None:
            print(f"  FAIL  {season} {player_id} {column}: not found")
            failed += 1
            continue
        if abs(got - expected) <= tol:
            print(f"  ok    {season} {player_id} {column} = {got:>7.1f}  (expected {expected})")
        else:
            print(
                f"  FAIL  {season} {player_id} {column} = {got:>7.1f}  "
                f"(expected {expected}, tol {tol})"
            )
            failed += 1
    if failed:
        print(f"\n{failed} validation checks failed.")
        return 1
    print("\nAll validation checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
