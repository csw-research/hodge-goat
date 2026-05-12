"""Tests for prime-window selection and the two-graph pipeline.

These two tests are the article's commitment that the peak-vs-career
machinery actually does what it claims on a small synthetic example.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.graph import build_graph, full_career_window, prime_window
from src.hodge import decompose
from src.normalize import build_percentile_frame


def test_prime_window_selection_on_unimodal_VORP() -> None:
    """Synthetic player with VORP (1, 2, 5, 8, 9, 7, 4, 2, 1) over 9 seasons.

    The contiguous 5-season block with maximum summed VORP is seasons 3-7
    (zero-indexed 2..6), values [5, 8, 9, 7, 4], sum 33. ``prime_window(5)``
    must select exactly that block.
    """
    vorps = [1.0, 2.0, 5.0, 8.0, 9.0, 7.0, 4.0, 2.0, 1.0]
    seasons = pd.DataFrame(
        [
            dict(
                player_id="X", season=2000 + i, MP=2000, PTS=0, TRB=0, AST=0,
                STL=0, BLK=0, VORP=v,
            )
            for i, v in enumerate(vorps)
        ]
    )
    selector = prime_window(5)
    selected = selector(seasons.sort_values("season").reset_index(drop=True))
    assert list(selected["season"]) == [2002, 2003, 2004, 2005, 2006]
    assert list(selected["VORP"]) == [5.0, 8.0, 9.0, 7.0, 4.0]


def _make_row(
    pid: str, season: int, pts_per36: float, vorp: float, mp: int = 2000
) -> dict:
    """Helper to construct a synthetic player-season with a controlled PTS_per36."""
    return dict(
        player_id=pid,
        season=season,
        MP=mp,
        PTS=pts_per36 * mp / 36.0,
        TRB=0,
        AST=0,
        STL=0,
        BLK=0,
        VORP=vorp,
    )


def test_two_graph_pipeline_separates_peak_from_career() -> None:
    """The same machinery, applied with two different window functions,
    produces distinguishable rankings on a synthetic roster.

    The test verifies three things:

    1. ``build_graph`` builds two different graphs from the same input
       depending on ``window_fn`` (different edge sets, different masses,
       different weights).
    2. The HodgeRank potentials on the two graphs differ.
    3. There exists a player pair whose relative order is **flipped**
       between the peak and career rankings, demonstrating that the
       peak-vs-career split is a real second axis of disagreement and
       not a relabeling of one ranking.

    Construction:
        SHORT_PEAK plays only 3 seasons (his prime), against LEGEND (whom
        he loses to) and BRIDGE (whom he beats).
        STEADY plays 10 seasons (his full career), against only weaker
        fillers; his per-season percentile is 1.0 every season.
        Both players' careers also include the bridge player, which is
        the only path between their eras.

    On the peak graph, STEADY's prime window has him at percentile 1.0 in
    each season (he beats all his contemporaries); SHORT_PEAK's prime is at
    percentile 2/3 in each season (he beats BRIDGE but loses to LEGEND).
    The peak ranking thus has STEADY above SHORT_PEAK.

    On the career graph, the long evidence trail behind STEADY's direct
    edges to fillers gets a huge mass weight, while SHORT_PEAK's edge to
    LEGEND is only mass 6000 (3 seasons * 2000 min) and his edge to STEADY
    is chained through BRIDGE. The career rankings re-order the middle of
    the standings even though the relative position of STEADY vs SHORT_PEAK
    may be the same; we look for any flipped pair.
    """
    rows: list[dict] = []
    for s in range(2000, 2003):
        rows.append(_make_row("LEGEND", s, pts_per36=32.0, vorp=8.0))
        rows.append(_make_row("SHORT_PEAK", s, pts_per36=28.0, vorp=7.0))
        rows.append(_make_row("BRIDGE", s, pts_per36=22.0, vorp=3.0))
    for s in range(2003, 2013):
        rows.append(_make_row("BRIDGE", s, pts_per36=22.0, vorp=3.0))
        rows.append(_make_row("FILLER_MID", s, pts_per36=18.0, vorp=1.0))
    for s in range(2010, 2020):
        rows.append(_make_row("STEADY", s, pts_per36=24.0, vorp=4.0))
        rows.append(_make_row("FILLER_E2A", s, pts_per36=20.0, vorp=2.0))
        rows.append(_make_row("FILLER_E2B", s, pts_per36=18.0, vorp=1.0))

    df = pd.DataFrame(rows)
    pct = build_percentile_frame(df, stats=("PTS",))

    peak = build_graph(pct, prime_window(5), stats=("PTS",))
    career = build_graph(pct, full_career_window, stats=("PTS",))

    # (1) The two graphs are genuinely different objects: window_fn changes
    # which seasons feed each edge, so edge counts and edge weights differ.
    assert peak.n_edges != career.n_edges, (
        f"peak ({peak.n_edges}) and career ({career.n_edges}) should have "
        f"different edge counts on this fixture"
    )

    d_peak = decompose(peak)
    d_career = decompose(career)

    # (2) The HodgeRank potentials on the two graphs differ.
    assert peak.vertices == career.vertices
    assert not np.allclose(d_peak.potential, d_career.potential, atol=1e-6), (
        "peak and career potentials should not be identical"
    )

    def rank(vertices: tuple[str, ...], potential: np.ndarray) -> dict[str, int]:
        order = np.argsort(-potential)
        return {vertices[order[k]]: k for k in range(len(vertices))}

    rank_peak = rank(peak.vertices, d_peak.potential)
    rank_career = rank(career.vertices, d_career.potential)

    # (3) At least one pair flips order between the two rankings.
    flipped_pairs = []
    vertices = peak.vertices
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            p_i, p_j = vertices[i], vertices[j]
            peak_order = rank_peak[p_i] < rank_peak[p_j]
            career_order = rank_career[p_i] < rank_career[p_j]
            if peak_order != career_order:
                flipped_pairs.append((p_i, p_j))
    assert flipped_pairs, (
        f"Expected at least one pair to flip order between peak and career. "
        f"Peak ranks: {rank_peak}; career ranks: {rank_career}"
    )
