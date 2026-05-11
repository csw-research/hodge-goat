"""Build the pairwise dominance graph from a per-season percentile frame.

A single ``build_graph(player_seasons, window_fn)`` produces either the peak
graph or the career graph, parametrized by the temporal window each player
contributes. The same construction runs twice in the article; that is the
"pairwise comparison graph, twice" of Section 2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.constants import ALL_DOMINANCE_STATS, DEFAULT_PRIME_WINDOW_YEARS


# ----------------------------------------------------------------------------
# Window functions
# ----------------------------------------------------------------------------
def full_career_window(seasons: pd.DataFrame) -> pd.DataFrame:
    """Return every season of the player; the identity window.

    Parameters
    ----------
    seasons : DataFrame
        All season rows for one player, sorted by season.

    Returns
    -------
    DataFrame
        The same frame; the career graph weights every season the player
        played.
    """
    return seasons


def prime_window(
    n_years: int = DEFAULT_PRIME_WINDOW_YEARS,
    *,
    score_col: str = "VORP",
    fallback_col: str = "WS",
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Return a window function selecting the contiguous ``n_years``-season block
    with maximum summed ``score_col`` (VORP), falling back to ``fallback_col``
    (WS) when ``score_col`` is missing (pre-1973-74).

    A player with fewer than ``n_years`` seasons returns all their seasons.

    Parameters
    ----------
    n_years : int
        Window length.
    score_col : str
        Primary score for choosing the prime window.
    fallback_col : str
        Used when ``score_col`` is all-NaN for this player (pre-1973-74).

    Returns
    -------
    Callable[[DataFrame], DataFrame]
        A function suitable to pass to ``build_graph``.
    """

    def _window(seasons: pd.DataFrame) -> pd.DataFrame:
        if len(seasons) <= n_years:
            return seasons
        # Sort defensively.
        seasons = seasons.sort_values("season").reset_index(drop=True)
        score = pd.to_numeric(seasons.get(score_col), errors="coerce")
        if score.isna().all():
            score = pd.to_numeric(seasons.get(fallback_col), errors="coerce")
        if score.isna().all():
            # Final fallback: use minutes played as the score.
            score = pd.to_numeric(seasons.get("MP"), errors="coerce").fillna(0.0)
        score = score.fillna(0.0).to_numpy()
        # Sliding window sum of length n_years.
        window_sums = np.convolve(score, np.ones(n_years), mode="valid")
        best_start = int(np.argmax(window_sums))
        return seasons.iloc[best_start : best_start + n_years].reset_index(drop=True)

    _window.__name__ = f"prime_window_{n_years}"
    return _window


# ----------------------------------------------------------------------------
# Dominance edge construction
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DominanceGraph:
    """A pairwise dominance graph.

    Attributes
    ----------
    vertices : tuple[str, ...]
        Player ids, in canonical order (the order used by every edge index).
    edges : tuple[tuple[int, int], ...]
        Ordered pairs ``(i, j)`` with ``i < j`` indicating an edge between
        ``vertices[i]`` and ``vertices[j]``.
    weights : numpy.ndarray
        1-D array of antisymmetric edge weights; ``weights[k] = w(i, j)``
        with the convention that positive means ``vertices[i]`` dominates
        ``vertices[j]``.
    edge_mass : numpy.ndarray
        1-D array of nonnegative edge "evidence weights" (total overlap
        minutes used to build the edge). Drives the weighted HodgeRank
        solve in ``hodge.decompose``; higher edge mass means the
        least-squares fit pays more attention to that edge. Defaults to
        all-ones if not supplied.
    """

    vertices: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    weights: np.ndarray
    edge_mass: np.ndarray | None = None

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def mass(self) -> np.ndarray:
        """Edge mass, falling back to ones if no mass was specified."""
        if self.edge_mass is None:
            return np.ones(self.n_edges, dtype=float)
        return np.asarray(self.edge_mass, dtype=float)

    def vertex_index(self, player_id: str) -> int:
        return self.vertices.index(player_id)


def _player_windowed_seasons(
    player_seasons: pd.DataFrame,
    window_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Apply ``window_fn`` to each player's seasons and return a player->frame map."""
    out: dict[str, pd.DataFrame] = {}
    for pid, sub in player_seasons.groupby("player_id"):
        sub_sorted = sub.sort_values("season").reset_index(drop=True)
        out[str(pid)] = window_fn(sub_sorted)
    return out


def _direct_dominance(
    a: pd.DataFrame,
    b: pd.DataFrame,
    stats: tuple[str, ...],
) -> tuple[float, float]:
    """Compute the direct dominance ``a`` over ``b`` from overlapping seasons.

    Returns
    -------
    weight : float
        Minutes-weighted mean of the per-season per-stat percentile
        differential ``pct_a - pct_b`` over the seasons both players appear
        in. NaN if there is no usable overlap.
    weight_mass : float
        Total overlap minutes used in the weighting; the natural confidence
        proxy for the edge. 0.0 if no overlap.
    """
    if a.empty or b.empty:
        return float("nan"), 0.0
    # Merge on season so we can compute per-stat percentile differentials
    # season-by-season.
    pct_cols = [f"pct_{s}" for s in stats]
    cols_needed = ["season", "MP"] + pct_cols
    a_sub = a[[c for c in cols_needed if c in a.columns]].copy()
    b_sub = b[[c for c in cols_needed if c in b.columns]].copy()
    if a_sub.empty or b_sub.empty:
        return float("nan"), 0.0
    merged = a_sub.merge(b_sub, on="season", suffixes=("_a", "_b"))
    if merged.empty:
        return float("nan"), 0.0
    # Per-season per-stat differential, averaged over usable stats.
    diffs = []
    minutes_weights = []
    for _, row in merged.iterrows():
        per_stat_diffs = []
        for stat in stats:
            col_a = f"pct_{stat}_a"
            col_b = f"pct_{stat}_b"
            if col_a in row and col_b in row:
                va = row[col_a]
                vb = row[col_b]
                if pd.notna(va) and pd.notna(vb):
                    per_stat_diffs.append(va - vb)
        if not per_stat_diffs:
            continue
        # Minutes weight is the smaller of the two MPs (we can only compare
        # over the minutes both played in that season).
        ma = row.get("MP_a", 0.0) or 0.0
        mb = row.get("MP_b", 0.0) or 0.0
        weight = float(min(ma, mb))
        if weight <= 0:
            continue
        diffs.append(float(np.mean(per_stat_diffs)))
        minutes_weights.append(weight)
    if not diffs:
        return float("nan"), 0.0
    diffs_arr = np.array(diffs)
    weights_arr = np.array(minutes_weights)
    total_w = float(weights_arr.sum())
    weighted_mean = float(np.average(diffs_arr, weights=weights_arr))
    return weighted_mean, total_w


def _chained_dominance(
    a: pd.DataFrame,
    b: pd.DataFrame,
    bridges: dict[str, pd.DataFrame],
    stats: tuple[str, ...],
) -> tuple[float, float]:
    """Chained dominance ``a`` over ``b`` via bridge players ``Z``.

    For each candidate Z, requires Z to overlap *both* ``a`` and ``b``. The
    bridge weight is ``min(overlap_minutes(a, Z), overlap_minutes(Z, b))``.

    Returns (weight, weight_mass). NaN if no usable bridge exists.
    """
    bridge_values: list[float] = []
    bridge_weights: list[float] = []
    for _, z in bridges.items():
        w_az, mass_az = _direct_dominance(a, z, stats)
        if np.isnan(w_az) or mass_az <= 0:
            continue
        w_zb, mass_zb = _direct_dominance(z, b, stats)
        if np.isnan(w_zb) or mass_zb <= 0:
            continue
        bridge_values.append(w_az + w_zb)
        bridge_weights.append(min(mass_az, mass_zb))
    if not bridge_values:
        return float("nan"), 0.0
    weights_arr = np.array(bridge_weights)
    values_arr = np.array(bridge_values)
    total_w = float(weights_arr.sum())
    weighted_mean = float(np.average(values_arr, weights=weights_arr))
    return weighted_mean, total_w


def build_graph(
    player_seasons: pd.DataFrame,
    window_fn: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    eligible_players: list[str] | None = None,
    stats: tuple[str, ...] = ALL_DOMINANCE_STATS,
    allow_chaining: bool = True,
) -> DominanceGraph:
    """Build a pairwise dominance graph from a percentile frame and a window rule.

    The same function builds both G_peak and G_career; the difference is the
    ``window_fn``.

    Parameters
    ----------
    player_seasons : DataFrame
        Output of ``normalize.build_percentile_frame``. Must contain
        ``player_id``, ``season``, ``MP`` and the ``pct_{stat}`` columns.
    window_fn : Callable
        Per-player window selector. Pass ``full_career_window`` for the
        career graph; pass ``prime_window(5)`` for the peak graph.
    eligible_players : list of str, optional
        Restrict vertices to these player ids. If None, every player_id in
        ``player_seasons`` becomes a vertex.
    stats : tuple of str
        Dominance stats; defaults to the project list.
    allow_chaining : bool
        If True (default), bridge non-overlapping pairs via a chained
        comparison. If False, omit non-overlapping edges entirely.

    Returns
    -------
    DominanceGraph
    """
    if eligible_players is None:
        eligible_players = sorted(player_seasons["player_id"].dropna().unique().tolist())
    seasons_by_player = _player_windowed_seasons(player_seasons, window_fn)
    # Restrict to eligible players that actually have at least one row.
    vertices = tuple(
        p for p in eligible_players
        if p in seasons_by_player and not seasons_by_player[p].empty
    )
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    masses: list[float] = []

    # First pass: direct edges. Track which pairs were covered so the chained
    # pass can fill in the rest.
    covered: set[tuple[int, int]] = set()
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            a = seasons_by_player[vertices[i]]
            b = seasons_by_player[vertices[j]]
            w, mass = _direct_dominance(a, b, stats)
            if not np.isnan(w) and mass > 0:
                edges.append((i, j))
                weights.append(w)
                masses.append(mass)
                covered.add((i, j))

    if allow_chaining:
        # Build a set of bridge-candidate frames once.
        bridges_all = {
            p: seasons_by_player[p]
            for p in vertices
            if not seasons_by_player[p].empty
        }
        for i in range(len(vertices)):
            for j in range(i + 1, len(vertices)):
                if (i, j) in covered:
                    continue
                a = seasons_by_player[vertices[i]]
                b = seasons_by_player[vertices[j]]
                # Bridges must not be a or b themselves.
                bridges = {
                    p: f for p, f in bridges_all.items()
                    if p != vertices[i] and p != vertices[j]
                }
                w, mass = _chained_dominance(a, b, bridges, stats)
                if not np.isnan(w) and mass > 0:
                    edges.append((i, j))
                    weights.append(w)
                    masses.append(mass)

    return DominanceGraph(
        vertices=vertices,
        edges=tuple(edges),
        weights=np.asarray(weights, dtype=float),
        edge_mass=np.asarray(masses, dtype=float),
    )


__all__ = [
    "DominanceGraph",
    "build_graph",
    "full_career_window",
    "prime_window",
]
