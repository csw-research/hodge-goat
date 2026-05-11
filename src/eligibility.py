"""Eligibility filter for the article's vertex set.

A player is **eligible** if any of:
    - any positive MVP vote share in any season,
    - any All-NBA First Team selection,
    - Hall of Fame inductee (Player category),
    - top quartile of career VORP among players with >= 6000 minutes
      (post-1973-74 careers), or top quartile of career WS among the same
      cohort restricted to pre-1973-74 careers.

This matches PLAN.md \u00a71.1, with the documented hybrid: VORP for the post-1973
cohort and WS for the pre-1973 fallback.
"""

from __future__ import annotations

import pandas as pd

from src.constants import (
    ADVANCED_FIRST_SEASON,
    ELIGIBILITY_VORP_QUANTILE,
    ELIGIBILITY_WS_QUANTILE,
    MIN_CAREER_MINUTES_FOR_QUARTILE,
)


def build_career_totals(player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-player career totals from a player-season frame.

    Drops per-team subrows (BBR's "NTM" rows are the season-combined ones)
    so we count each player-season once. Returns one row per player with:
    ``player_id, last_season, career_MP, career_VORP, career_WS``.
    """
    # When a player was traded mid-season, BBR emits "2TM"/"3TM"/etc. rows
    # that are the season-combined totals; per-team rows are also present.
    # Keep only the combined row when it exists.
    df = player_seasons.copy()
    df["__tm_str"] = df.get("Tm", "").astype(str)
    df["__is_combined"] = df["__tm_str"].str.fullmatch(r"\dTM").fillna(False)

    def collapse(group: pd.DataFrame) -> pd.DataFrame:
        if group["__is_combined"].any():
            return group[group["__is_combined"]]
        return group

    collapsed = df.groupby(["player_id", "season"], group_keys=False).apply(collapse)
    grouped = collapsed.groupby("player_id")
    totals = pd.DataFrame(
        {
            "career_MP": grouped["MP"].sum(min_count=1),
            "career_VORP": grouped["VORP"].sum(min_count=1)
            if "VORP" in collapsed.columns
            else 0.0,
            "career_WS": grouped["WS"].sum(min_count=1)
            if "WS" in collapsed.columns
            else 0.0,
            "last_season": grouped["season"].max(),
            "first_season": grouped["season"].min(),
        }
    ).reset_index()
    return totals


def build_eligibility(
    player_seasons: pd.DataFrame,
    mvp: pd.DataFrame,
    all_nba_1: pd.DataFrame,
    hof: pd.DataFrame,
) -> pd.DataFrame:
    """Compose the eligibility frame.

    Returns a DataFrame indexed by ``player_id`` with boolean columns
    indicating which criterion qualified the player, plus an overall
    ``eligible`` flag and a ``reason`` string for the first matching
    criterion.
    """
    totals = build_career_totals(player_seasons)

    # Cohorts for the top-quartile criterion.
    eligible_for_pool = totals["career_MP"] >= MIN_CAREER_MINUTES_FOR_QUARTILE
    pool = totals[eligible_for_pool].copy()

    # Post-1973 cohort: career mostly post-1973-74. We use "first_season >=
    # ADVANCED_FIRST_SEASON" as the operational definition; players whose
    # careers straddle the boundary are placed in the pre cohort to be safe
    # (their VORP is partial).
    post_mask = pool["first_season"] >= ADVANCED_FIRST_SEASON
    pre_mask = ~post_mask

    vorp_threshold = (
        pool.loc[post_mask, "career_VORP"].quantile(ELIGIBILITY_VORP_QUANTILE)
        if post_mask.sum() > 0
        else float("inf")
    )
    ws_threshold = (
        pool.loc[pre_mask, "career_WS"].quantile(ELIGIBILITY_WS_QUANTILE)
        if pre_mask.sum() > 0
        else float("inf")
    )

    pool["top_quartile"] = False
    pool.loc[post_mask & (pool["career_VORP"] >= vorp_threshold), "top_quartile"] = True
    pool.loc[pre_mask & (pool["career_WS"] >= ws_threshold), "top_quartile"] = True

    has_mvp = set(mvp["player_id"].dropna().unique())
    has_all_nba_1 = set(all_nba_1["player_id"].dropna().unique())
    is_hof = set(hof["player_id"].dropna().unique())

    out = pool[["player_id", "career_MP", "career_VORP", "career_WS",
                "first_season", "last_season", "top_quartile"]].copy()
    out["has_mvp"] = out["player_id"].isin(has_mvp)
    out["has_all_nba_1"] = out["player_id"].isin(has_all_nba_1)
    out["is_hof"] = out["player_id"].isin(is_hof)

    out["eligible"] = (
        out["has_mvp"] | out["has_all_nba_1"] | out["is_hof"] | out["top_quartile"]
    )

    # Reason string: first matching criterion in priority order.
    def reason_for(row: pd.Series) -> str:
        if row["has_mvp"]:
            return "mvp"
        if row["has_all_nba_1"]:
            return "all_nba_1"
        if row["is_hof"]:
            return "hof"
        if row["top_quartile"]:
            return "top_quartile"
        return ""

    out["reason"] = out.apply(reason_for, axis=1)
    return out


__all__ = ["build_career_totals", "build_eligibility"]
