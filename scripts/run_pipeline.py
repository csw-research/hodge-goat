"""Run the full data + analysis pipeline.

Steps:
    1. Scrape every season totals + advanced page (cached after the first run).
    2. Scrape MVP voting boards, All-NBA First Team, Hall of Fame.
    3. Build the eligibility filter; report counts.
    4. Build G_peak and G_career on the eligible vertex set.
    5. Run HodgeRank, PageRank, Tropical Eigenvector on each.
    6. Compute I_H, I_C, I_G on each.
    7. Write headline results to data/processed/results.parquet (or similar).
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from src.awards import (
    fetch_all_nba_first_team,
    fetch_hall_of_fame_players,
    fetch_mvp_history,
)
from src.constants import (
    ALL_DOMINANCE_STATS,
    CURRENT_SEASON_END,
    FIRST_SEASON_END,
    PROCESSED_DIR,
    RANDOM_SEED,
)
from src.eligibility import build_eligibility
from src.graph import build_graph, full_career_window, prime_window
from src.hodge import decompose
from src.indices import (
    cyclicity_index,
    irrationality_index,
    rankable_fraction,
)
from src.normalize import build_percentile_frame
from src.rankings import pagerank, ranks_from_scores, tropical_eigenvector
from src.scrape import Scraper, scrape_all_seasons


log = logging.getLogger(__name__)


def main() -> int:  # pragma: no cover - thin CLI
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log.info("Step 1: scrape every season %d-%d (cached)", FIRST_SEASON_END, CURRENT_SEASON_END)
    scraper = Scraper()
    player_seasons = scrape_all_seasons(
        FIRST_SEASON_END, CURRENT_SEASON_END, scraper=scraper
    )
    log.info("  %d player-season rows", len(player_seasons))
    player_seasons.to_parquet(PROCESSED_DIR / "player_seasons.parquet", index=False)

    log.info("Step 2: scrape awards / All-NBA 1st / HoF")
    mvp = fetch_mvp_history(scraper)
    all_nba_1 = fetch_all_nba_first_team(scraper)
    hof = fetch_hall_of_fame_players(scraper)
    log.info(
        "  MVP rows: %d, All-NBA-1 rows: %d, HoF players: %d",
        len(mvp), len(all_nba_1), len(hof),
    )
    mvp.to_parquet(PROCESSED_DIR / "mvp_votes.parquet", index=False)
    all_nba_1.to_parquet(PROCESSED_DIR / "all_nba_first.parquet", index=False)
    hof.to_parquet(PROCESSED_DIR / "hof.parquet", index=False)

    log.info("Step 3: build eligibility filter")
    eligibility = build_eligibility(player_seasons, mvp, all_nba_1, hof)
    eligible = eligibility[eligibility["eligible"]]
    log.info("  eligible: %d players", len(eligible))
    log.info("  by reason: %s", eligible["reason"].value_counts().to_dict())
    eligibility.to_parquet(PROCESSED_DIR / "eligibility.parquet", index=False)

    log.info("Step 4: build percentile frame and both graphs")
    pct = build_percentile_frame(player_seasons)
    pct.to_parquet(PROCESSED_DIR / "percentile_frame.parquet", index=False)
    eligible_ids = sorted(eligible["player_id"].unique().tolist())

    log.info("  building G_peak (prime_window 5)")
    peak = build_graph(
        pct, prime_window(5), eligible_players=eligible_ids,
        stats=ALL_DOMINANCE_STATS,
    )
    log.info("  G_peak: %d vertices, %d edges", peak.n_vertices, peak.n_edges)

    log.info("  building G_career (full career)")
    career = build_graph(
        pct, full_career_window, eligible_players=eligible_ids,
        stats=ALL_DOMINANCE_STATS,
    )
    log.info("  G_career: %d vertices, %d edges", career.n_vertices, career.n_edges)

    log.info("Step 5-6: decompose and compute indices on each")
    d_peak = decompose(peak)
    d_career = decompose(career)

    i_h_peak = irrationality_index(d_peak)
    i_c_peak = cyclicity_index(d_peak)
    i_g_peak = rankable_fraction(d_peak)
    i_h_career = irrationality_index(d_career)
    i_c_career = cyclicity_index(d_career)
    i_g_career = rankable_fraction(d_career)
    log.info("  G_peak:   I_H=%.4f  I_C=%.4f  I_G=%.4f", i_h_peak, i_c_peak, i_g_peak)
    log.info("  G_career: I_H=%.4f  I_C=%.4f  I_G=%.4f", i_h_career, i_c_career, i_g_career)

    log.info("Step 7: write headline frames")
    # Top 25 by HodgeRank on each graph.
    def top_table(vertices: tuple[str, ...], potential: np.ndarray, k: int) -> pd.DataFrame:
        order = np.argsort(-potential)
        return pd.DataFrame(
            {
                "rank": np.arange(1, k + 1),
                "player_id": [vertices[i] for i in order[:k]],
                "potential": potential[order[:k]],
            }
        )

    top_peak = top_table(peak.vertices, d_peak.potential, 25)
    top_career = top_table(career.vertices, d_career.potential, 25)
    top_peak.to_parquet(PROCESSED_DIR / "top25_peak.parquet", index=False)
    top_career.to_parquet(PROCESSED_DIR / "top25_career.parquet", index=False)
    log.info("Top 25 peak:\n%s", top_peak.to_string(index=False))
    log.info("Top 25 career:\n%s", top_career.to_string(index=False))

    # PageRank on the full graph; tropical eigenvector on a top-100 subset
    # (tropical closure is O(V^4) and would not finish on V=444).
    log.info("Computing PageRank on both graphs ...")
    pr_peak = pagerank(peak)
    pr_career = pagerank(career)

    log.info("Computing Tropical Eigenvector on top-100 subsets ...")
    from src.graph import DominanceGraph

    def _subset(graph: DominanceGraph, top_indices: list[int]) -> DominanceGraph:
        idx_set = set(top_indices)
        idx_map = {old: new for new, old in enumerate(top_indices)}
        new_edges: list[tuple[int, int]] = []
        new_weights: list[float] = []
        new_mass: list[float] = []
        for k, (i, j) in enumerate(graph.edges):
            if i in idx_set and j in idx_set:
                ni, nj = idx_map[i], idx_map[j]
                if ni > nj:
                    ni, nj = nj, ni
                    new_edges.append((ni, nj))
                    new_weights.append(-graph.weights[k])
                else:
                    new_edges.append((ni, nj))
                    new_weights.append(float(graph.weights[k]))
                new_mass.append(float(graph.mass[k]))
        return DominanceGraph(
            vertices=tuple(graph.vertices[i] for i in top_indices),
            edges=tuple(new_edges),
            weights=np.asarray(new_weights, dtype=float),
            edge_mass=np.asarray(new_mass, dtype=float),
        )

    top_peak_idx = list(np.argsort(-d_peak.potential)[:100])
    top_career_idx = list(np.argsort(-d_career.potential)[:100])
    peak_sub = _subset(peak, top_peak_idx)
    career_sub = _subset(career, top_career_idx)
    te_peak_sub = tropical_eigenvector(peak_sub)
    te_career_sub = tropical_eigenvector(career_sub)

    te_peak = np.full(peak.n_vertices, np.nan)
    te_career = np.full(career.n_vertices, np.nan)
    for k, vi in enumerate(top_peak_idx):
        te_peak[vi] = te_peak_sub[k]
    for k, vi in enumerate(top_career_idx):
        te_career[vi] = te_career_sub[k]

    master = pd.DataFrame({"player_id": peak.vertices})
    master["s_peak"] = d_peak.potential
    master["s_career"] = d_career.potential
    master["pagerank_peak"] = pr_peak
    master["pagerank_career"] = pr_career
    master["tropical_peak"] = te_peak
    master["tropical_career"] = te_career
    master["rank_hodge_peak"] = ranks_from_scores(d_peak.potential)
    master["rank_hodge_career"] = ranks_from_scores(d_career.potential)
    master["rank_pagerank_peak"] = ranks_from_scores(pr_peak)
    master["rank_pagerank_career"] = ranks_from_scores(pr_career)
    # Tropical ranks are only defined on the top-100; non-top vertices get -1.
    rank_te_peak = np.full(peak.n_vertices, -1, dtype=int)
    rank_te_career = np.full(career.n_vertices, -1, dtype=int)
    finite_peak = np.isfinite(te_peak)
    finite_career = np.isfinite(te_career)
    if finite_peak.any():
        rank_te_peak[finite_peak] = ranks_from_scores(te_peak[finite_peak])
    if finite_career.any():
        rank_te_career[finite_career] = ranks_from_scores(te_career[finite_career])
    master["rank_tropical_peak"] = rank_te_peak
    master["rank_tropical_career"] = rank_te_career
    master.to_parquet(PROCESSED_DIR / "rankings_master.parquet", index=False)

    # Headline indices to a small parquet.
    indices_df = pd.DataFrame(
        {
            "graph": ["peak", "career"],
            "I_H": [i_h_peak, i_h_career],
            "I_C": [i_c_peak, i_c_career],
            "I_G": [i_g_peak, i_g_career],
            "n_vertices": [peak.n_vertices, career.n_vertices],
            "n_edges": [peak.n_edges, career.n_edges],
        }
    )
    indices_df.to_parquet(PROCESSED_DIR / "indices.parquet", index=False)
    log.info("indices:\n%s", indices_df.to_string(index=False))

    log.info("Done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
