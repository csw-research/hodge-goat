"""Generate every figure for the article.

Run after ``scripts/run_pipeline.py`` to populate ``figures/``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.constants import (
    ALL_DOMINANCE_STATS,
    FIRST_SEASON_END,
    CURRENT_SEASON_END,
    PROCESSED_DIR,
)
from src.graph import (
    DominanceGraph,
    build_graph,
    full_career_window,
    prime_window,
)
from src.hodge import decompose
from src.indices import (
    cyclicity_index,
    induced_4_cycles,
    irrationality_index,
    four_cycle_harmonic_mass,
    top_triangle_curls,
)
from src.normalize import build_percentile_frame
from src.viz import (
    figure_1_checkerboard,
    figure_2_hodge_decomposition,
    figure_3_rps_triangle,
    figure_4_harmonic_4_cycle,
    figure_5_top25_both,
    figure_6_method_disagreement,
    figure_7_irrationality_over_time,
    figure_8_correlation_heatmap,
    figure_9_dimension_disagreement,
    figure_10_prime_window_robustness,
)


log = logging.getLogger(__name__)


def _name_master(master: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    """Add a 'name' column from player_seasons['Player']."""
    names = (
        seasons.dropna(subset=["Player"])
        .groupby("player_id")["Player"]
        .first()
        .to_dict()
    )
    out = master.copy()
    out["name"] = out["player_id"].map(names).fillna(out["player_id"])
    return out


def _replace_ids_with_names(df: pd.DataFrame, name_map: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["player_id"] = df["player_id"].map(lambda p: name_map.get(p, p))
    return df


def main() -> int:  # pragma: no cover
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    log.info("loading processed frames")
    master = pd.read_parquet(PROCESSED_DIR / "rankings_master.parquet")
    seasons = pd.read_parquet(PROCESSED_DIR / "player_seasons.parquet")
    name_map = (
        seasons.dropna(subset=["Player"])
        .groupby("player_id")["Player"]
        .first()
        .to_dict()
    )
    top_peak = pd.read_parquet(PROCESSED_DIR / "top25_peak.parquet")
    top_career = pd.read_parquet(PROCESSED_DIR / "top25_career.parquet")
    eligibility = pd.read_parquet(PROCESSED_DIR / "eligibility.parquet")
    pct = pd.read_parquet(PROCESSED_DIR / "percentile_frame.parquet")
    eligible_ids = sorted(eligibility[eligibility["eligible"]]["player_id"].unique().tolist())

    # Replace player_ids with display names in top tables.
    top_peak = _replace_ids_with_names(top_peak, name_map)
    top_career = _replace_ids_with_names(top_career, name_map)
    master_named = _name_master(master, seasons)

    log.info("figure 1: checkerboard")
    figure_1_checkerboard()
    log.info("figure 2: hodge decomposition")
    figure_2_hodge_decomposition()

    log.info("figure 3 and 4: real-data triangles and cycles")
    peak = build_graph(
        pct, prime_window(5), eligible_players=eligible_ids,
        stats=ALL_DOMINANCE_STATS,
    )
    career = build_graph(
        pct, full_career_window, eligible_players=eligible_ids,
        stats=ALL_DOMINANCE_STATS,
    )
    # Restrict figure 3 to the top-50 peak players (named cycles look better
    # on a smaller, recognizable subset).
    top_peak_idx = list(np.argsort(-decompose(peak).potential)[:60])
    peak_sub_vertices = tuple(peak.vertices[i] for i in top_peak_idx)
    # Filter edges to those between top-60 vertices.
    keep_set = set(top_peak_idx)
    idx_map = {old: new for new, old in enumerate(top_peak_idx)}
    new_edges, new_weights, new_mass = [], [], []
    for k, (i, j) in enumerate(peak.edges):
        if i in keep_set and j in keep_set:
            ni, nj = idx_map[i], idx_map[j]
            if ni > nj:
                ni, nj = nj, ni
                new_edges.append((ni, nj))
                new_weights.append(-peak.weights[k])
            else:
                new_edges.append((ni, nj))
                new_weights.append(float(peak.weights[k]))
            new_mass.append(float(peak.mass[k]))
    peak_sub = DominanceGraph(
        vertices=tuple(name_map.get(v, v) for v in peak_sub_vertices),
        edges=tuple(new_edges),
        weights=np.asarray(new_weights, dtype=float),
        edge_mass=np.asarray(new_mass, dtype=float),
    )
    figure_3_rps_triangle(peak_sub)

    # Figure 4: induced 4-cycles need a sparse graph (chained-dominance
    # makes the graph too dense). Build a HoF-only peak graph without
    # chaining and search there.
    log.info("  building HoF-only peak graph without chaining (for figure 4)")
    hof = pd.read_parquet(PROCESSED_DIR / "hof.parquet")
    hof_ids = sorted(set(hof["player_id"].tolist()) & set(pct["player_id"].unique()))
    peak_hof = build_graph(
        pct, prime_window(5), eligible_players=hof_ids,
        stats=ALL_DOMINANCE_STATS, allow_chaining=False,
    )
    # Replace ids with names in the subgraph for figure labelling.
    peak_hof_named = DominanceGraph(
        vertices=tuple(name_map.get(v, v) for v in peak_hof.vertices),
        edges=peak_hof.edges,
        weights=peak_hof.weights,
        edge_mass=peak_hof.edge_mass,
    )
    d_hof = decompose(peak_hof_named)
    cycles = induced_4_cycles(peak_hof_named)
    log.info("  HoF peak graph: %d vertices, %d edges, %d induced 4-cycles",
             peak_hof_named.n_vertices, peak_hof_named.n_edges, len(cycles))
    best_cycle = None
    if cycles:
        scored = sorted(
            cycles,
            key=lambda c: abs(four_cycle_harmonic_mass(peak_hof_named, d_hof, c)),
            reverse=True,
        )
        best_cycle = scored[0]
        labels = [peak_hof_named.vertices[v] for v in best_cycle]
        log.info("  best 4-cycle: %s harmonic mass %+.4f",
                 labels,
                 four_cycle_harmonic_mass(peak_hof_named, d_hof, best_cycle))
    figure_4_harmonic_4_cycle(
        peak_hof_named, d_hof, best_cycle,
        title="Harmonic 4-cycle on the HoF peak dominance graph (no chaining)",
    )

    log.info("figure 5: top-25 lists")
    figure_5_top25_both(top_peak, top_career)

    log.info("figure 6: method disagreement (career)")
    # Replace ids with names in the master frame for labels.
    master_for_plot = master_named.copy()
    master_for_plot["player_id"] = master_for_plot["name"]
    figure_6_method_disagreement(master_for_plot, top_n=50)

    log.info("figure 7: irrationality over time (sliding 20-yr window)")
    history_rows: list[dict] = []
    for center in range(FIRST_SEASON_END + 11, CURRENT_SEASON_END - 9):
        lo, hi = center - 10, center + 10
        # Players whose career midpoint falls in [lo, hi]
        elig_sub = eligibility[eligibility["eligible"]].copy()
        elig_sub["midpoint"] = (elig_sub["first_season"] + elig_sub["last_season"]) / 2
        sub_ids = elig_sub[
            (elig_sub["midpoint"] >= lo) & (elig_sub["midpoint"] <= hi)
        ]["player_id"].tolist()
        if len(sub_ids) < 8:
            continue
        try:
            p = build_graph(pct, prime_window(5), eligible_players=sub_ids,
                            stats=ALL_DOMINANCE_STATS)
            c = build_graph(pct, full_career_window, eligible_players=sub_ids,
                            stats=ALL_DOMINANCE_STATS)
            if p.n_edges < 10 or c.n_edges < 10:
                continue
            history_rows.append({
                "window_center": center,
                "I_H_peak": irrationality_index(decompose(p)),
                "I_H_career": irrationality_index(decompose(c)),
                "n_players": len(sub_ids),
            })
        except Exception as e:
            log.warning("  window %d failed: %s", center, e)
    history_df = pd.DataFrame(history_rows)
    history_df.to_parquet(PROCESSED_DIR / "irrationality_history.parquet", index=False)
    if not history_df.empty:
        figure_7_irrationality_over_time(history_df)

    log.info("figure 8: correlation heatmap")
    # Build extras frame: career VORP, WS, championships (approximated by MVP shares)
    careers = (
        seasons.groupby("player_id")
        .agg(career_WS=("WS", "sum"), career_VORP=("VORP", "sum"))
        .reset_index()
    )
    extras = master_named[["player_id", "name"]].merge(careers, on="player_id", how="left")
    extras = extras.drop(columns=["name"])
    figure_8_correlation_heatmap(master_for_plot, extras=extras.assign(
        player_id=extras["player_id"].map(lambda p: name_map.get(p, p))
    ))

    log.info("figure 9: dimension disagreement")
    figure_9_dimension_disagreement(master_for_plot)

    log.info("figure 10: prime-window robustness (3, 5, 7)")
    rankings_by_window: dict[int, pd.DataFrame] = {}
    for win in (3, 5, 7):
        g = build_graph(pct, prime_window(win), eligible_players=eligible_ids,
                        stats=ALL_DOMINANCE_STATS)
        d = decompose(g)
        top_idx = np.argsort(-d.potential)[:25]
        rankings_by_window[win] = pd.DataFrame({
            "rank": np.arange(1, 26),
            "player_id": [name_map.get(g.vertices[i], g.vertices[i]) for i in top_idx],
            "potential": d.potential[top_idx],
        })
    figure_10_prime_window_robustness(rankings_by_window)

    log.info("done")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
