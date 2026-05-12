"""Run HodgeRank on four dominance signals and compare.

Signals (single-stat, summed-edge aggregation, default sum_scale = 1000 minutes):
    - PER  (Hollinger's Player Efficiency Rating)
    - WS   (per-season Win Shares)
    - VORP (per-season Value Over Replacement Player; pre-1974 NaN)
    - PTS  (per-season total points)

For each signal we build G_peak and G_career, decompose, and record I_H,
I_C, I_G, plus the top-25 lists. Cross-signal Spearman correlations are
reported so the article can argue the structural findings are stable
across signal choices even when the named top-25 changes.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.constants import PROCESSED_DIR
from src.eligibility import build_eligibility
from src.graph import build_graph, full_career_window, prime_window
from src.hodge import decompose
from src.indices import cyclicity_index, irrationality_index, rankable_fraction
from src.normalize import build_percentile_frame
from src.rankings import ranks_from_scores


log = logging.getLogger(__name__)


SIGNALS: tuple[str, ...] = ("PER", "WS", "VORP", "PTS")


def main() -> int:  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    log.info("loading processed frames")
    seasons = pd.read_parquet(PROCESSED_DIR / "player_seasons.parquet")
    elig = pd.read_parquet(PROCESSED_DIR / "eligibility.parquet")
    eligible_ids = sorted(elig[elig["eligible"]]["player_id"].unique().tolist())
    name_map = (
        seasons.dropna(subset=["Player"])
        .groupby("player_id")["Player"]
        .first()
        .to_dict()
    )

    indices_rows: list[dict] = []
    rank_frames: dict[tuple[str, str], pd.DataFrame] = {}

    for signal in SIGNALS:
        log.info("=" * 60)
        log.info("Signal: %s", signal)
        pct = build_percentile_frame(seasons, stats=(signal,))
        peak = build_graph(
            pct, prime_window(5), eligible_players=eligible_ids,
            stats=(signal,),
        )
        career = build_graph(
            pct, full_career_window, eligible_players=eligible_ids,
            stats=(signal,),
        )
        log.info("  peak: %d vertices, %d edges", peak.n_vertices, peak.n_edges)
        log.info("  career: %d vertices, %d edges", career.n_vertices, career.n_edges)

        d_peak = decompose(peak)
        d_career = decompose(career)
        for graph_kind, g, d in [("peak", peak, d_peak), ("career", career, d_career)]:
            row = {
                "signal": signal,
                "graph": graph_kind,
                "I_H": irrationality_index(d),
                "I_C": cyclicity_index(d),
                "I_G": rankable_fraction(d),
                "n_vertices": g.n_vertices,
                "n_edges": g.n_edges,
            }
            indices_rows.append(row)
            log.info(
                "  %s graph: I_H=%.5f I_C=%.5f I_G=%.5f",
                graph_kind, row["I_H"], row["I_C"], row["I_G"],
            )
            # Top 25 with named players.
            top_idx = np.argsort(-d.potential)[:25]
            top_df = pd.DataFrame(
                {
                    "rank": np.arange(1, 26),
                    "player_id": [g.vertices[i] for i in top_idx],
                    "name": [name_map.get(g.vertices[i], g.vertices[i]) for i in top_idx],
                    "potential": d.potential[top_idx],
                }
            )
            rank_frames[(signal, graph_kind)] = top_df
            log.info("  top 5 %s: %s", graph_kind, ", ".join(top_df["name"].head(5).tolist()))

        # Save per-signal full HodgeRank potentials (for cross-signal correlation).
        rank_frames[(signal, "peak_full")] = pd.DataFrame({
            "player_id": peak.vertices,
            "s_peak": d_peak.potential,
            "rank_peak": ranks_from_scores(d_peak.potential),
        })
        rank_frames[(signal, "career_full")] = pd.DataFrame({
            "player_id": career.vertices,
            "s_career": d_career.potential,
            "rank_career": ranks_from_scores(d_career.potential),
        })

    indices_df = pd.DataFrame(indices_rows)
    indices_df.to_parquet(PROCESSED_DIR / "multi_signal_indices.parquet", index=False)
    log.info("Indices across signals:\n%s", indices_df.to_string(index=False))

    # Cross-signal Spearman correlations on the career graph.
    log.info("\nCross-signal Spearman correlations (career rankings, top-100 union):")
    career_frames = [
        rank_frames[(s, "career_full")].rename(columns={"rank_career": f"rank_{s}"})[["player_id", f"rank_{s}"]]
        for s in SIGNALS
    ]
    merged = career_frames[0]
    for fr in career_frames[1:]:
        merged = merged.merge(fr, on="player_id", how="outer")
    rank_cols = [f"rank_{s}" for s in SIGNALS]
    # Spearman on the union of each signal's top 100.
    top100_union = set()
    for s in SIGNALS:
        top100_union |= set(rank_frames[(s, "career_full")].nsmallest(100, "rank_career")["player_id"].tolist())
    sub = merged[merged["player_id"].isin(top100_union)]
    corr = sub[rank_cols].corr(method="spearman").round(3)
    log.info("\n%s", corr.to_string())
    corr.to_parquet(PROCESSED_DIR / "multi_signal_correlation_career.parquet")

    # Same for peak.
    peak_frames = [
        rank_frames[(s, "peak_full")].rename(columns={"rank_peak": f"rank_{s}"})[["player_id", f"rank_{s}"]]
        for s in SIGNALS
    ]
    merged_peak = peak_frames[0]
    for fr in peak_frames[1:]:
        merged_peak = merged_peak.merge(fr, on="player_id", how="outer")
    rank_cols_peak = [f"rank_{s}" for s in SIGNALS]
    top100_peak_union = set()
    for s in SIGNALS:
        top100_peak_union |= set(rank_frames[(s, "peak_full")].nsmallest(100, "rank_peak")["player_id"].tolist())
    sub_peak = merged_peak[merged_peak["player_id"].isin(top100_peak_union)]
    corr_peak = sub_peak[rank_cols_peak].corr(method="spearman").round(3)
    log.info("Peak cross-signal Spearman:\n%s", corr_peak.to_string())
    corr_peak.to_parquet(PROCESSED_DIR / "multi_signal_correlation_peak.parquet")

    # Save top-25 lists side by side.
    panels: list[pd.DataFrame] = []
    for s in SIGNALS:
        for kind in ("peak", "career"):
            df = rank_frames[(s, kind)].copy()
            df["signal"] = s
            df["graph"] = kind
            panels.append(df[["signal", "graph", "rank", "player_id", "name", "potential"]])
    panel_df = pd.concat(panels, ignore_index=True)
    panel_df.to_parquet(PROCESSED_DIR / "multi_signal_top25.parquet", index=False)
    log.info("Wrote multi_signal_top25.parquet")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
