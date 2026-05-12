"""Per-season empirical CDF transforms for era-neutral comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import (
    ALL_DOMINANCE_STATS,
    MIN_QUALIFYING_MINUTES_PER_SEASON,
    PER_MIN_STATS,
    RATE_STATS,
)


def per_36(value: float | None, minutes: float | None) -> float:
    """Return ``value * 36 / minutes``, or NaN if minutes <= 0 or either input is NaN."""
    if value is None or minutes is None:
        return float("nan")
    if not np.isfinite(value) or not np.isfinite(minutes) or minutes <= 0:
        return float("nan")
    return float(value) * 36.0 / float(minutes)


def add_per_min_columns(player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Add per-36-minute columns for the counting stats used in dominance.

    The added columns are ``{stat}_per36`` for stat in ``PER_MIN_STATS`` plus
    ``VORP_per_min`` (already a rate quantity but per-game-scaled in BBR; we
    rescale to per-minute so a 1500-MP threshold is meaningful).
    """
    df = player_seasons.copy()
    mp = df.get("MP")
    for stat in PER_MIN_STATS:
        if stat in df.columns and mp is not None:
            df[f"{stat}_per36"] = df.apply(
                lambda r, s=stat: per_36(r.get(s), r.get("MP")), axis=1
            )
    # VORP is per BBR a per-2400-minute estimate, but for our purposes we want
    # a per-minute version that aligns with the percentile transform.
    if "VORP" in df.columns and mp is not None:
        df["VORP_per_min"] = df.apply(
            lambda r: (r["VORP"] / r["MP"]) if (
                pd.notna(r.get("VORP")) and pd.notna(r.get("MP")) and r["MP"] > 0
            ) else float("nan"),
            axis=1,
        )
    return df


def _qualifying_mask(df: pd.DataFrame, min_minutes: int) -> pd.Series:
    """Boolean mask of rows with at least ``min_minutes`` MP."""
    mp = pd.to_numeric(df.get("MP"), errors="coerce")
    return mp.fillna(0) >= min_minutes


def _stat_column_name(stat: str) -> str:
    """Return the column name used for percentile-ing a given dominance stat."""
    if stat in PER_MIN_STATS:
        return f"{stat}_per36"
    if stat == "VORP_per_min":
        return "VORP_per_min"
    # The remaining rate stats come from BBR. The dominance-stat label uses
    # ASCII identifiers (TS_pct, WS_per_48) internally; map to the actual
    # column the scraper produces.
    return {
        "TS_pct": "TS%",
        "USG_pct": "USG%",
        "WS_per_48": "WS/48",
        "WS": "WS",
        "BPM": "BPM",
    }.get(stat, stat)


def add_percentile_columns(
    player_seasons: pd.DataFrame,
    *,
    stats: tuple[str, ...] = ALL_DOMINANCE_STATS,
    min_minutes: int = MIN_QUALIFYING_MINUTES_PER_SEASON,
    z_cap: float = 3.0,
) -> pd.DataFrame:
    """Add per-season **z-score-percentile** columns ``pct_{stat}``.

    For each season ``s`` and each stat in ``stats``:
        - Restrict to qualifying players (MP >= ``min_minutes``).
        - Compute the z-score of the stat among qualifiers.
        - Clip to ``[-z_cap, +z_cap]`` to keep extreme outliers bounded.
        - Map the clipped z-score to the unit interval via the bijection
          ``pct = (z + z_cap) / (2 z_cap)`` so 0.5 = season mean.
        - Rows that do not qualify get NaN.
        - Stats that are NaN for the player-season (missing-stat era) get NaN.

    The z-score transform replaces the empirical CDF used in the first
    version of the article's pipeline because the CDF compresses the very
    top of the distribution (everyone above the 99th percentile maps to 1.0
    regardless of their absolute lead), making the largest historical
    outliers indistinguishable from any 1.0-percentile contemporary. With
    z-scores capped at z_cap = 3 and rescaled to [0, 1] the same
    "percentile-differential" interpretation holds (each ``pct`` is in
    [0, 1] and aggregation is identical), but the tail spread is preserved.

    Parameters
    ----------
    player_seasons : pandas.DataFrame
        Must include ``season``, ``MP``, and the source columns for each stat.
    stats : tuple of str
        Dominance stat keys; defaults to the project list in ``constants.py``.
    min_minutes : int
        Minutes threshold for qualifying.
    z_cap : float
        Absolute-value cap for the per-season z-score. Defaults to 3.

    Returns
    -------
    pandas.DataFrame
        Copy of input with one ``pct_{stat}`` column per stat in ``stats``.
    """
    df = player_seasons.copy()
    if not all(col in df.columns for col in ("season", "MP")):
        raise ValueError("player_seasons must contain 'season' and 'MP' columns")
    qualifies = _qualifying_mask(df, min_minutes)
    for stat in stats:
        src_col = _stat_column_name(stat)
        out_col = f"pct_{stat}"
        df[out_col] = float("nan")
        if src_col not in df.columns:
            continue
        for season, idx in df.groupby("season").indices.items():
            block = df.loc[idx]
            mask = qualifies.loc[idx] & block[src_col].notna()
            if mask.sum() < 2:
                continue
            sub = block.loc[mask]
            values = sub[src_col].astype(float).to_numpy()
            mean = values.mean()
            std = values.std(ddof=0)
            if std <= 0:
                continue
            z = (values - mean) / std
            z = np.clip(z, -z_cap, z_cap)
            scaled = (z + z_cap) / (2.0 * z_cap)
            df.loc[sub.index, out_col] = scaled
    return df


# ----------------------------------------------------------------------------
# Convenience: build the percentile frame used by graph.py
# ----------------------------------------------------------------------------
def build_percentile_frame(
    player_seasons: pd.DataFrame,
    *,
    stats: tuple[str, ...] = ALL_DOMINANCE_STATS,
) -> pd.DataFrame:
    """End-to-end: per-36 columns, then per-season percentiles, then return frame.

    The returned frame has all original columns plus the per-36 and ``pct_*``
    columns. Rows are *not* filtered by qualifying status; only the percentile
    transform restricts to qualifying players, and non-qualifiers carry NaN in
    the ``pct_*`` columns.
    """
    df = add_per_min_columns(player_seasons)
    df = add_percentile_columns(df, stats=stats)
    return df


__all__ = [
    "per_36",
    "add_per_min_columns",
    "add_percentile_columns",
    "build_percentile_frame",
    "PER_MIN_STATS",
    "RATE_STATS",
    "ALL_DOMINANCE_STATS",
]
