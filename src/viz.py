"""All publication-quality figures for the article.

Style commitments:
    - Serif font (Times, via STIX under Matplotlib).
    - 9 pt axis labels, 8 pt tick labels.
    - Max 5 inches wide.
    - Vector PDF output.
    - No color-only encoding: every series uses linestyle and marker shape too.
    - Line widths 0.6 to 1.0 pt.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.constants import FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED
from src.graph import DominanceGraph
from src.hodge import decompose
from src.indices import top_triangle_curls
from src.rankings import (
    hodgerank,
    pagerank,
    ranks_from_scores,
    tropical_eigenvector,
)

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Style helper
# ----------------------------------------------------------------------------
def configure_style() -> None:
    """Configure Matplotlib for Mathematics Magazine submission."""
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIX"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 0.8,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _save(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pdf"
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Figure 1: the checkerboard analogue (Tran's-theorem witnesses)
# ----------------------------------------------------------------------------
def _draw_small_graph(
    ax: plt.Axes,
    graph: DominanceGraph,
    *,
    title: str,
    layout_seed: int = 1,
) -> None:
    G = nx.Graph()
    G.add_nodes_from(graph.vertices)
    for (i, j), w in zip(graph.edges, graph.weights):
        G.add_edge(graph.vertices[i], graph.vertices[j], weight=float(w))
    pos = nx.circular_layout(G)
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.8, edge_color="black")
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color="white", edgecolors="black",
        node_size=420, linewidths=0.8,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_family="serif", font_size=8)
    ax.set_title(title, fontsize=9, pad=4)
    ax.set_aspect("equal")
    ax.axis("off")


def figure_1_checkerboard(out_dir: Path | None = None) -> Path:
    """Three small graphs on which the three methods disagree.

    Mirrors Figure 1 in Segregation Surfaces (three patterns, same D index;
    here three graphs, mutually disagreeing HodgeRank / PageRank / tropical
    rankings).
    """
    configure_style()

    # Three constructed examples (vertex labels are deliberately abstract:
    # they stand in for a real basketball debate where reasonable methods
    # disagree).
    examples: list[tuple[str, DominanceGraph, dict[str, list[str]]]] = []

    # Example 1: Tran's-theorem witness from tests (seed 42).
    g1 = DominanceGraph(
        vertices=("A", "B", "C", "D"),
        edges=((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        weights=np.array([-2.65, 2.20, 0.61, 1.25, -2.88, 2.82]),
    )
    # Example 2: a 4-vertex graph that produces a different disagreement.
    g2 = DominanceGraph(
        vertices=("A", "B", "C", "D"),
        edges=((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        weights=np.array([+1.0, -0.5, +2.5, +1.5, +0.2, -1.8]),
    )
    # Example 3: a 5-vertex graph (the K_4 + apex, more visual interest).
    g3 = DominanceGraph(
        vertices=("A", "B", "C", "D", "E"),
        edges=((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3),
               (1, 4), (2, 3), (2, 4), (3, 4)),
        weights=np.array([0.4, -1.0, 1.2, 0.8, 1.4, -0.6, 0.7, 1.5, -0.3, 1.1]),
    )

    fig, axes = plt.subplots(2, 3, figsize=(5.0, 4.2),
                             gridspec_kw={"height_ratios": [1.6, 1.0]})

    panels = [
        ("(a)", g1),
        ("(b)", g2),
        ("(c)", g3),
    ]
    for ax, (lab, g) in zip(axes[0], panels):
        _draw_small_graph(ax, g, title=lab)

    # Bottom row: rankings table per graph.
    for ax, (lab, g) in zip(axes[1], panels):
        ax.axis("off")
        h = hodgerank(g)
        pr = pagerank(g)
        te = tropical_eigenvector(g)
        order_h = [g.vertices[i] for i in np.argsort(-h)]
        order_p = [g.vertices[i] for i in np.argsort(-pr)]
        order_t = [g.vertices[i] for i in np.argsort(-te)]
        table_text = (
            f"HodgeRank: {' > '.join(order_h)}\n"
            f"PageRank:  {' > '.join(order_p)}\n"
            f"Tropical:  {' > '.join(order_t)}"
        )
        ax.text(0.0, 0.95, table_text, family="monospace", fontsize=7.5,
                ha="left", va="top", transform=ax.transAxes)

    fig.suptitle("Three small graphs on which three classical rankings disagree",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, "figure_01_checkerboard", out_dir)


# ----------------------------------------------------------------------------
# Figure 2: the Hodge decomposition visualized on a small example
# ----------------------------------------------------------------------------
def figure_2_hodge_decomposition(out_dir: Path | None = None) -> Path:
    """A 6-vertex graph drawn three times: raw flow, gradient, curl+harmonic."""
    configure_style()
    rng = np.random.default_rng(RANDOM_SEED)
    # Construct a 6-vertex graph: 5 triangles + one induced 4-cycle.
    vertices = tuple(f"P{i+1}" for i in range(6))
    # Edges: a "wheel"-ish structure to get both triangles and a 4-cycle.
    edges = (
        (0, 1), (0, 2), (0, 5), (1, 2), (1, 3),
        (2, 3), (2, 4), (3, 4), (3, 5), (4, 5),
    )
    # Generic antisymmetric weights.
    weights = rng.uniform(-1.5, 1.5, size=len(edges))
    graph = DominanceGraph(vertices=vertices, edges=edges, weights=weights)
    d = decompose(graph)

    # Layout: spring with a fixed seed for reproducibility.
    G = nx.Graph()
    G.add_nodes_from(vertices)
    G.add_edges_from([(vertices[i], vertices[j]) for i, j in edges])
    pos = nx.spring_layout(G, seed=2)

    fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.0))
    for ax, vals, title in zip(
        axes,
        [graph.weights, d.gradient, d.curl + d.harmonic],
        ["raw flow $w$",
         "gradient $\\nabla s$",
         "curl + harmonic"],
    ):
        # Edge widths from |vals|.
        max_abs = max(0.1, float(np.max(np.abs(vals))))
        widths = 0.6 + 1.6 * (np.abs(vals) / max_abs)
        edge_colors = ["black" if v >= 0 else "0.55" for v in vals]
        edge_styles = ["-" if v >= 0 else "--" for v in vals]
        for k, (i, j) in enumerate(edges):
            u, v = vertices[i], vertices[j]
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1],
                    color=edge_colors[k], linewidth=widths[k],
                    linestyle=edge_styles[k], zorder=1)
        ax.scatter([pos[v][0] for v in vertices], [pos[v][1] for v in vertices],
                   s=180, facecolors="white", edgecolors="black",
                   linewidths=0.6, zorder=2)
        for v in vertices:
            ax.text(pos[v][0], pos[v][1], v, ha="center", va="center",
                    fontsize=7, family="serif")
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle("Hodge decomposition of an edge flow on a 6-vertex graph",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "figure_02_hodge_decomposition", out_dir)


# ----------------------------------------------------------------------------
# Figures 3 and 4: real-data RPS triangle and harmonic 4-cycle
# ----------------------------------------------------------------------------
def figure_3_rps_triangle(
    peak_graph: DominanceGraph,
    out_dir: Path | None = None,
) -> Path | None:
    """Find the highest-curl triangle on G_peak and plot it with edge labels."""
    configure_style()
    d = decompose(peak_graph)
    contribs = top_triangle_curls(peak_graph, d, n=1)
    if not contribs:
        log.warning("no triangles on G_peak")
        return None
    tri = contribs[0]
    a, b, c = tri.a, tri.b, tri.c
    labels = [peak_graph.vertices[a], peak_graph.vertices[b], peak_graph.vertices[c]]
    edge_index = {e: k for k, e in enumerate(peak_graph.edges)}
    w_ab = peak_graph.weights[edge_index[(a, b)]]
    w_ac = peak_graph.weights[edge_index[(a, c)]]
    w_bc = peak_graph.weights[edge_index[(b, c)]]

    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    # Place vertices on an equilateral triangle.
    pts = np.array([[0.5, 0.866], [0.0, 0.0], [1.0, 0.0]])
    for k, (i, j, w) in enumerate(
        [(0, 1, w_ab), (0, 2, w_ac), (1, 2, w_bc)]
    ):
        x = [pts[i, 0], pts[j, 0]]
        y = [pts[i, 1], pts[j, 1]]
        ax.plot(x, y, color="black", linewidth=0.9)
        midx, midy = np.mean(x), np.mean(y)
        ax.text(midx, midy, f"{w:+.2f}", ha="center", va="center",
                fontsize=8, family="serif",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.scatter(pts[:, 0], pts[:, 1], s=280, facecolors="white",
               edgecolors="black", linewidths=0.8, zorder=2)
    for k, label in enumerate(labels):
        ax.text(pts[k, 0], pts[k, 1] + 0.06, label, ha="center", va="bottom",
                fontsize=8, family="serif")
    ax.text(0.5, -0.15,
            f"curl on triangle = {tri.curl_value:+.3f}",
            ha="center", va="top", fontsize=8, family="serif",
            transform=ax.transAxes)
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.3, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Largest-curl triangle on the peak graph", fontsize=9)
    return _save(fig, "figure_03_rps_triangle", out_dir)


def figure_4_harmonic_4_cycle(
    graph: DominanceGraph,
    decomp,
    cycle: tuple[int, int, int, int] | None,
    *,
    title: str = "Harmonic 4-cycle on the dominance graph",
    out_dir: Path | None = None,
    name: str = "figure_04_harmonic_4_cycle",
) -> Path | None:
    """Plot a named harmonic 4-cycle with edge weights."""
    configure_style()
    if cycle is None:
        log.warning("no 4-cycle provided for figure 4")
        return None
    a, b, c, d_v = cycle
    labels = [graph.vertices[v] for v in cycle]
    edge_index = {e: k for k, e in enumerate(graph.edges)}

    def signed_w(i: int, j: int) -> float:
        key = (min(i, j), max(i, j))
        sign = 1.0 if (i, j) == key else -1.0
        return float(graph.weights[edge_index[key]] * sign)

    w_ab = signed_w(a, b)
    w_bc = signed_w(b, c)
    w_cd = signed_w(c, d_v)
    w_da = signed_w(d_v, a)

    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    pts = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    edges_to_plot = [(0, 1, w_ab), (1, 2, w_bc), (2, 3, w_cd), (3, 0, w_da)]
    for (i, j, w) in edges_to_plot:
        ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                color="black", linewidth=0.9)
        midx = 0.5 * (pts[i, 0] + pts[j, 0])
        midy = 0.5 * (pts[i, 1] + pts[j, 1])
        ax.text(midx, midy, f"{w:+.2f}", ha="center", va="center",
                fontsize=8, family="serif",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.scatter(pts[:, 0], pts[:, 1], s=320, facecolors="white",
               edgecolors="black", linewidths=0.8, zorder=2)
    offsets = [(0, 0.07), (0, 0.07), (0, -0.10), (0, -0.10)]
    for k, label in enumerate(labels):
        ax.text(pts[k, 0] + offsets[k][0], pts[k, 1] + offsets[k][1],
                label, ha="center", va="bottom" if offsets[k][1] > 0 else "top",
                fontsize=8, family="serif")
    cycle_sum = w_ab + w_bc + w_cd + w_da
    ax.text(0.5, -0.15, f"signed sum around cycle = {cycle_sum:+.3f}",
            ha="center", va="top", fontsize=8, family="serif",
            transform=ax.transAxes)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.3, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    return _save(fig, name, out_dir)


# ----------------------------------------------------------------------------
# Figure 5: top-25 lists on both graphs
# ----------------------------------------------------------------------------
def figure_5_top25_both(
    peak_top: pd.DataFrame,
    career_top: pd.DataFrame,
    *,
    out_dir: Path | None = None,
) -> Path:
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 5.8), sharex=False)
    for ax, df, title in zip(
        axes, [peak_top, career_top], ["peak", "career"]
    ):
        labels = df["player_id"].tolist()[::-1]  # reverse so #1 is at top
        vals = df["potential"].tolist()[::-1]
        y = np.arange(len(labels))
        ax.barh(y, vals, color="0.4", edgecolor="black", linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel("HodgeRank potential $s$", fontsize=8)
        ax.set_title(f"Top 25, {title} graph", fontsize=9)
        ax.grid(axis="x", linewidth=0.3, color="0.85")
        ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, "figure_05_top25_both", out_dir)


# ----------------------------------------------------------------------------
# Figure 6: method disagreement scatter on the career graph
# ----------------------------------------------------------------------------
def figure_6_method_disagreement(
    master: pd.DataFrame,
    *,
    top_n: int = 50,
    out_dir: Path | None = None,
) -> Path:
    configure_style()
    sub = master.sort_values("rank_hodge_career").head(top_n).copy()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(sub["rank_hodge_career"], sub["rank_pagerank_career"],
               s=24, marker="o", facecolors="white", edgecolors="black",
               linewidths=0.6)
    lo = 0
    hi = top_n + 1
    ax.plot([lo, hi], [lo, hi], color="0.5", linewidth=0.6,
            linestyle="--", zorder=0)
    # Label the most off-diagonal players.
    sub["disagreement"] = (
        sub["rank_pagerank_career"] - sub["rank_hodge_career"]
    ).abs()
    labelled = sub.nlargest(10, "disagreement")
    for _, row in labelled.iterrows():
        ax.annotate(
            row["player_id"],
            xy=(row["rank_hodge_career"], row["rank_pagerank_career"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6.5,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax.set_xlabel("HodgeRank rank (career)", fontsize=8)
    ax.set_ylabel("PageRank rank (career)", fontsize=8)
    ax.set_title("Method disagreement on the career graph", fontsize=9)
    ax.grid(linewidth=0.3, color="0.9")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, "figure_06_method_disagreement", out_dir)


# ----------------------------------------------------------------------------
# Figure 7: irrationality index over time
# ----------------------------------------------------------------------------
def figure_7_irrationality_over_time(
    history_df: pd.DataFrame,
    *,
    out_dir: Path | None = None,
) -> Path:
    """``history_df`` has columns ``window_center, I_H_peak, I_H_career``."""
    configure_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(history_df["window_center"], history_df["I_H_peak"],
            color="black", linestyle="-", marker="o", markersize=3.0,
            linewidth=0.8, label="$I_H$ on peak graph")
    ax.plot(history_df["window_center"], history_df["I_H_career"],
            color="0.4", linestyle="--", marker="s", markersize=3.0,
            linewidth=0.8, label="$I_H$ on career graph")
    ax.set_xlabel("window center year (20-yr sliding window)", fontsize=8)
    ax.set_ylabel("irrationality index $I_H$", fontsize=8)
    ax.set_title("How irreducibly cyclic is the GOAT debate over time?",
                 fontsize=9)
    ax.grid(linewidth=0.3, color="0.9")
    ax.set_axisbelow(True)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    return _save(fig, "figure_07_irrationality_over_time", out_dir)


# ----------------------------------------------------------------------------
# Figure 8: correlation heatmap on the top 100 of the career ranking
# ----------------------------------------------------------------------------
def figure_8_correlation_heatmap(
    master: pd.DataFrame,
    extras: pd.DataFrame | None = None,
    *,
    top_n: int = 100,
    out_dir: Path | None = None,
) -> Path:
    configure_style()
    sub = master.sort_values("rank_hodge_career").head(top_n).copy()
    cols_master = [
        "s_peak", "s_career",
        "pagerank_peak", "pagerank_career",
        "tropical_peak", "tropical_career",
    ]
    if extras is not None:
        merged = sub.merge(extras, on="player_id", how="left")
    else:
        merged = sub
    keep = [c for c in cols_master if c in merged.columns]
    if extras is not None:
        keep += [c for c in extras.columns if c != "player_id"]
    keep = [c for c in keep if c in merged.columns]
    mat = merged[keep].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    im = ax.imshow(mat.values, cmap="Greys", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(keep)))
    ax.set_yticks(range(len(keep)))
    ax.set_xticklabels(keep, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(keep, fontsize=7)
    for i in range(len(keep)):
        for j in range(len(keep)):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(v) > 0.5 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title(f"Spearman correlations on the top {top_n} (career)",
                 fontsize=9)
    fig.tight_layout()
    return _save(fig, "figure_08_correlation_heatmap", out_dir)


# ----------------------------------------------------------------------------
# Figure 9: dimension-disagreement plot (the headline image)
# ----------------------------------------------------------------------------
def figure_9_dimension_disagreement(
    master: pd.DataFrame,
    *,
    top_n: int = 50,
    label_top_diag: int = 8,
    label_top_off_diag: int = 12,
    out_dir: Path | None = None,
) -> Path:
    configure_style()
    union_idx = (
        set(master.sort_values("rank_hodge_peak").head(top_n)["player_id"])
        | set(master.sort_values("rank_hodge_career").head(top_n)["player_id"])
    )
    sub = master[master["player_id"].isin(union_idx)].copy()
    sub["disagreement"] = (sub["rank_hodge_peak"] - sub["rank_hodge_career"]).abs()

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    # Three sub-populations by linestyle of bounding circle.
    # On-diagonal consensus: small disagreement and both high (low rank number).
    consensus = sub[(sub["disagreement"] < 5) &
                    (sub["rank_hodge_peak"] < 25) &
                    (sub["rank_hodge_career"] < 25)]
    peak_heavy = sub[(sub["rank_hodge_peak"] < 25) &
                     (sub["rank_hodge_career"] - sub["rank_hodge_peak"] >= 10)]
    longevity_heavy = sub[(sub["rank_hodge_career"] < 25) &
                          (sub["rank_hodge_peak"] - sub["rank_hodge_career"] >= 10)]
    other = sub.drop(consensus.index.union(peak_heavy.index)
                     .union(longevity_heavy.index))

    ax.scatter(other["rank_hodge_peak"], other["rank_hodge_career"],
               s=18, marker="o", facecolors="white", edgecolors="0.6",
               linewidths=0.5, label="other")
    ax.scatter(consensus["rank_hodge_peak"], consensus["rank_hodge_career"],
               s=30, marker="o", facecolors="black", edgecolors="black",
               linewidths=0.6, label="consensus")
    ax.scatter(peak_heavy["rank_hodge_peak"], peak_heavy["rank_hodge_career"],
               s=30, marker="^", facecolors="white", edgecolors="black",
               linewidths=0.8, label="peak-heavy")
    ax.scatter(longevity_heavy["rank_hodge_peak"],
               longevity_heavy["rank_hodge_career"],
               s=30, marker="s", facecolors="white", edgecolors="black",
               linewidths=0.8, label="longevity-heavy")

    # Labels: consensus top few + biggest off-diagonal players.
    to_label = pd.concat([
        consensus.nsmallest(label_top_diag,
                            "rank_hodge_peak"),
        peak_heavy.nlargest(label_top_off_diag // 2, "disagreement"),
        longevity_heavy.nlargest(label_top_off_diag // 2, "disagreement"),
    ]).drop_duplicates(subset="player_id")
    for _, row in to_label.iterrows():
        ax.annotate(
            row["player_id"],
            xy=(row["rank_hodge_peak"], row["rank_hodge_career"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=6.5,
        )

    lim = max(sub["rank_hodge_peak"].max(), sub["rank_hodge_career"].max()) + 2
    ax.plot([0, lim], [0, lim], color="0.5", linestyle="--", linewidth=0.6,
            zorder=0)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("rank on peak HodgeRank", fontsize=8)
    ax.set_ylabel("rank on career HodgeRank", fontsize=8)
    ax.set_title("Dimension disagreement: peak vs. career ranks",
                 fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.grid(linewidth=0.3, color="0.9")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, "figure_09_dimension_disagreement", out_dir)


# ----------------------------------------------------------------------------
# Figure 10: prime-window robustness (3, 5, 7)
# ----------------------------------------------------------------------------
def figure_10_prime_window_robustness(
    rankings_by_window: dict[int, pd.DataFrame],
    *,
    top_n: int = 25,
    out_dir: Path | None = None,
) -> Path:
    configure_style()
    windows = sorted(rankings_by_window.keys())
    fig, axes = plt.subplots(1, len(windows), figsize=(5.0, 5.6), sharey=True)
    if len(windows) == 1:
        axes = [axes]
    for ax, w in zip(axes, windows):
        df = rankings_by_window[w].sort_values("potential", ascending=False).head(top_n)
        labels = df["player_id"].tolist()[::-1]
        vals = df["potential"].tolist()[::-1]
        y = np.arange(len(labels))
        ax.barh(y, vals, color="0.4", edgecolor="black", linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.0)
        ax.set_xlabel("$s$", fontsize=8)
        ax.set_title(f"prime window = {w} yrs", fontsize=9)
        ax.grid(axis="x", linewidth=0.3, color="0.85")
        ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, "figure_10_prime_window_robustness", out_dir)


# ----------------------------------------------------------------------------
# CLI: generate every figure that can be made from cached data
# ----------------------------------------------------------------------------
def main() -> int:  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configure_style()
    out_paths: list[Path] = []
    out_paths.append(figure_1_checkerboard())
    out_paths.append(figure_2_hodge_decomposition())

    # Real-data figures, only if the pipeline outputs exist.
    rankings_path = PROCESSED_DIR / "rankings_master.parquet"
    if rankings_path.exists():
        master = pd.read_parquet(rankings_path)
        peak_top = pd.read_parquet(PROCESSED_DIR / "top25_peak.parquet")
        career_top = pd.read_parquet(PROCESSED_DIR / "top25_career.parquet")
        out_paths.append(figure_5_top25_both(peak_top, career_top))
        out_paths.append(figure_6_method_disagreement(master))
        out_paths.append(figure_8_correlation_heatmap(master))
        out_paths.append(figure_9_dimension_disagreement(master))
    for p in out_paths:
        log.info("wrote %s", p)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
