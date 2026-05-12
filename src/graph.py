"""Build the pairwise dominance graph from a per-season percentile frame.

A single ``build_graph(player_seasons, window_fn)`` produces either the peak
graph or the career graph, parametrized by the temporal window each player
contributes. The same construction runs twice in the article; that is the
"pairwise comparison graph, twice" of Section 2.

Implementation: heavily vectorized so building both graphs on 400+ players
across 78 seasons finishes in seconds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.constants import (
    ALL_DOMINANCE_STATS,
    DEFAULT_PRIME_WINDOW_YEARS,
    DOMINANCE_STAT_WEIGHTS,
)


# ----------------------------------------------------------------------------
# Window functions
# ----------------------------------------------------------------------------
def full_career_window(seasons: pd.DataFrame) -> pd.DataFrame:
    """Identity window: return all of a player's seasons (career graph)."""
    return seasons


def prime_window(
    n_years: int = DEFAULT_PRIME_WINDOW_YEARS,
    *,
    score_col: str = "VORP",
    fallback_col: str = "WS",
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Return a function selecting the contiguous ``n_years``-season block
    with maximum summed ``score_col`` (VORP), falling back to ``fallback_col``
    (WS) when ``score_col`` is missing (pre-1973-74).
    """

    def _window(seasons: pd.DataFrame) -> pd.DataFrame:
        if len(seasons) <= n_years:
            return seasons
        seasons = seasons.sort_values("season").reset_index(drop=True)
        score = pd.to_numeric(seasons.get(score_col), errors="coerce")
        if score.isna().all():
            score = pd.to_numeric(seasons.get(fallback_col), errors="coerce")
        if score.isna().all():
            score = pd.to_numeric(seasons.get("MP"), errors="coerce").fillna(0.0)
        score = score.fillna(0.0).to_numpy()
        window_sums = np.convolve(score, np.ones(n_years), mode="valid")
        best_start = int(np.argmax(window_sums))
        return seasons.iloc[best_start : best_start + n_years].reset_index(drop=True)

    _window.__name__ = f"prime_window_{n_years}"
    return _window


# ----------------------------------------------------------------------------
# DominanceGraph
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DominanceGraph:
    """A pairwise dominance graph.

    Attributes
    ----------
    vertices : tuple[str, ...]
        Player ids, in canonical order.
    edges : tuple[tuple[int, int], ...]
        Ordered pairs ``(i, j)`` with ``i < j``.
    weights : numpy.ndarray
        Antisymmetric edge weights; positive means ``vertices[i]`` dominates
        ``vertices[j]``.
    edge_mass : numpy.ndarray
        Nonnegative evidence weights (overlap minutes); fed to the weighted
        HodgeRank solve.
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
        if self.edge_mass is None:
            return np.ones(self.n_edges, dtype=float)
        return np.asarray(self.edge_mass, dtype=float)

    def vertex_index(self, player_id: str) -> int:
        return self.vertices.index(player_id)


# ----------------------------------------------------------------------------
# Vectorized direct-dominance construction
# ----------------------------------------------------------------------------
def _apply_window(
    player_seasons: pd.DataFrame,
    window_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Apply ``window_fn`` to each player's seasons and concatenate the result."""
    chunks: list[pd.DataFrame] = []
    for pid, sub in player_seasons.groupby("player_id"):
        windowed = window_fn(sub.sort_values("season").reset_index(drop=True))
        chunks.append(windowed)
    if not chunks:
        return player_seasons.iloc[:0]
    return pd.concat(chunks, ignore_index=True)


def _build_direct_matrices(
    windowed: pd.DataFrame,
    vertices: tuple[str, ...],
    stats: tuple[str, ...],
    *,
    aggregation: str = "sum",
    sum_scale: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (D, M) with direct dominance and mass for every (i, j) pair.

    Per shared season ``s``, the per-stat per-pair contribution is

        DOMINANCE_STAT_WEIGHTS[x] * (pct_{i, x, s} - pct_{j, x, s})
                                  * min(MP_{i, s}, MP_{j, s})

    summed across stats present for both players (with the stat weights
    renormalized within each (i, j, season) cell to the subset of stats both
    players have valid data for).

    Cross-season aggregation depends on ``aggregation``:

        - ``"sum"`` (default): D is the **summed** minutes-weighted
          differential, divided by ``sum_scale`` (default 1000 minutes) so
          edge magnitudes stay O(1). A player with twice as many high-PER
          seasons against the same opponent at the same per-season gap
          gets twice the edge weight; this is the longevity-counts variant
          that makes the career graph reward total impact rather than
          mean per-season impact.
        - ``"mean"``: D is the minutes-weighted **mean** differential
          across shared seasons (the article's original variant); pure
          per-season percentile information, longevity neither rewarded
          nor penalized.

    M[i, j] is always the total overlap minutes summed across shared
    seasons; consumed by the weighted HodgeRank solve as evidence weight.
    """
    n = len(vertices)
    vidx = {v: k for k, v in enumerate(vertices)}
    pct_cols = [f"pct_{s}" for s in stats]
    pct_cols_present = [c for c in pct_cols if c in windowed.columns]
    stats_present = [s for s, c in zip(stats, pct_cols) if c in windowed.columns]
    if not pct_cols_present:
        return np.zeros((n, n)), np.zeros((n, n))
    raw_weights = np.array(
        [DOMINANCE_STAT_WEIGHTS.get(s, 1.0) for s in stats_present], dtype=float
    )

    rows = windowed[windowed["player_id"].isin(vidx)].copy()
    rows["__vidx"] = rows["player_id"].map(vidx).astype(int)
    rows["__mp"] = pd.to_numeric(rows["MP"], errors="coerce").fillna(0.0)

    sum_weighted_diff = np.zeros((n, n), dtype=float)
    sum_weight = np.zeros((n, n), dtype=float)

    for _, season_rows in rows.groupby("season"):
        if len(season_rows) < 2:
            continue
        pct = season_rows[pct_cols_present].to_numpy(dtype=float)
        valid = ~np.isnan(pct)
        mp = season_rows["__mp"].to_numpy(dtype=float)
        idx = season_rows["__vidx"].to_numpy(dtype=int)
        k = len(idx)
        if k < 2:
            continue
        pct_clean = np.where(valid, pct, 0.0)
        diff_sum = np.zeros((k, k), dtype=float)
        weight_sum = np.zeros((k, k), dtype=float)
        for x in range(pct.shape[1]):
            w_x = raw_weights[x]
            v_x = valid[:, x].astype(float)
            p_x = pct_clean[:, x]
            both = np.outer(v_x, v_x)
            diff_sum += w_x * both * (p_x[:, None] - p_x[None, :])
            weight_sum += w_x * both
        with np.errstate(invalid="ignore", divide="ignore"):
            stat_mean_diff = np.where(weight_sum > 0, diff_sum / weight_sum, 0.0)
        mp_pair = np.minimum(mp[:, None], mp[None, :])
        has_data = weight_sum > 0
        weighted = stat_mean_diff * mp_pair * has_data
        weight_only = mp_pair * has_data
        np.add.at(sum_weighted_diff, (idx[:, None], idx[None, :]), weighted)
        np.add.at(sum_weight, (idx[:, None], idx[None, :]), weight_only)

    np.fill_diagonal(sum_weighted_diff, 0.0)
    np.fill_diagonal(sum_weight, 0.0)
    if aggregation == "sum":
        D = sum_weighted_diff / float(sum_scale)
    elif aggregation == "mean":
        with np.errstate(invalid="ignore", divide="ignore"):
            D = np.where(sum_weight > 0, sum_weighted_diff / sum_weight, 0.0)
    else:
        raise ValueError(f"unknown aggregation {aggregation!r}")
    return D, sum_weight


# ----------------------------------------------------------------------------
# Chained-dominance fill, vectorized
# ----------------------------------------------------------------------------
def _chained_fill(
    D: np.ndarray, M: np.ndarray, has_direct: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fill missing pairs (where has_direct is False) by chained dominance.

    For each missing (i, j), the chained value is the
    minutes-weighted mean of (D[i, z] + D[z, j]) over bridges z with both
    M[i, z] > 0 and M[z, j] > 0. Weights are min(M[i, z], M[z, j]).

    Returns updated (D, M) matrices.
    """
    n = D.shape[0]
    # Mask of valid bridge edges.
    valid_edge = M > 0
    # For each pair (i, j) we want a sum over z of:
    #   weight_z = min(M[i, z], M[z, j]) * (valid[i, z] & valid[z, j])
    #   delta_z = D[i, z] + D[z, j]
    # We avoid the V^3 dense tensor for big V by working column-by-column
    # in z.
    chained_num = np.zeros_like(D)
    chained_den = np.zeros_like(D)
    for z in range(n):
        # vector ``in_z[i]`` = valid_edge[i, z] (edge between i and z exists)
        in_z = valid_edge[:, z]
        if not in_z.any():
            continue
        Mi = M[:, z] * in_z      # M[i, z] for i with valid edge
        Di = D[:, z]             # D[i, z]
        # For all j: min(M[i, z], M[z, j]) and (D[i, z] + D[z, j]).
        # M[z, j] = M[:, z][j] by symmetry; but we want a column not row.
        Mj = M[z, :]             # = M[:, z] by symmetry
        Dj = D[z, :]             # D[z, j]
        weight = np.minimum(Mi[:, None], Mj[None, :]) * in_z[:, None] * valid_edge[z, :][None, :]
        # On the j=z diagonal, in_z[z] may be False (no self-bridge), so the
        # diagonal contribution is zero by construction.
        delta = Di[:, None] + Dj[None, :]
        chained_num += weight * delta
        chained_den += weight
    np.fill_diagonal(chained_num, 0.0)
    np.fill_diagonal(chained_den, 0.0)

    # Where there is no direct edge but a chained estimate exists, fill.
    fill_mask = (~has_direct) & (chained_den > 0)
    D_out = D.copy()
    M_out = M.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        D_out[fill_mask] = chained_num[fill_mask] / chained_den[fill_mask]
    M_out[fill_mask] = chained_den[fill_mask]
    # Symmetrize: D antisymmetric, M symmetric.
    D_out = 0.5 * (D_out - D_out.T)
    M_out = 0.5 * (M_out + M_out.T)
    return D_out, M_out


# ----------------------------------------------------------------------------
# Top-level builder
# ----------------------------------------------------------------------------
def build_graph(
    player_seasons: pd.DataFrame,
    window_fn: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    eligible_players: list[str] | None = None,
    stats: tuple[str, ...] = ALL_DOMINANCE_STATS,
    allow_chaining: bool = True,
) -> DominanceGraph:
    """Build the pairwise dominance graph.

    Parameters
    ----------
    player_seasons : DataFrame
        Output of ``normalize.build_percentile_frame``, with ``pct_{stat}``
        columns and ``player_id``, ``season``, ``MP``.
    window_fn : Callable
        Per-player season selector. ``full_career_window`` for the career
        graph; ``prime_window(5)`` for the peak graph.
    eligible_players : list[str], optional
        Restrict vertices to these player ids.
    stats : tuple[str, ...]
        Dominance stats.
    allow_chaining : bool
        Fill missing pairs by chained comparison through bridge players.

    Returns
    -------
    DominanceGraph
    """
    windowed = _apply_window(player_seasons, window_fn)
    if eligible_players is None:
        vertices = tuple(sorted(windowed["player_id"].dropna().unique().tolist()))
    else:
        present = set(windowed["player_id"].dropna().unique().tolist())
        vertices = tuple(p for p in eligible_players if p in present)

    D, M = _build_direct_matrices(windowed, vertices, stats)
    has_direct = M > 0
    if allow_chaining:
        D, M = _chained_fill(D, M, has_direct)

    # Convert (D, M) into edge lists. Edge present iff M[i, j] > 0 for i < j.
    n = len(vertices)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    masses: list[float] = []
    iu, ju = np.triu_indices(n, k=1)
    edge_mass = M[iu, ju]
    edge_weight = D[iu, ju]
    present_mask = edge_mass > 0
    for i, j, w, m, present in zip(iu, ju, edge_weight, edge_mass, present_mask):
        if not present:
            continue
        edges.append((int(i), int(j)))
        weights.append(float(w))
        masses.append(float(m))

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
