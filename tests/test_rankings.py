"""Tests for HodgeRank, PageRank, Tropical Eigenvector.

The most important check is Tran's-theorem-style: on a constructed
comparison matrix the three methods produce *different* rankings of the
same vertices. That's the empirical manifestation of the article's
"checkerboard" rhetorical device.
"""

from __future__ import annotations

import numpy as np

from src.graph import DominanceGraph
from src.rankings import (
    hodgerank,
    pagerank,
    ranks_from_scores,
    tropical_eigenvector,
)


def test_hodgerank_matches_known_potential_on_gradient_flow(gradient_only_graph) -> None:
    """When the flow is the gradient of a known potential, HodgeRank recovers it.

    On a flow ``w_e = s[i] - s[j]`` for known ``s``, the gradient
    component is the whole flow and HodgeRank's potential equals ``s``
    up to an additive constant (the kernel of B_1^T).
    """
    s_hat = hodgerank(gradient_only_graph)
    # Recover the gradient and compare to the original flow.
    differences = np.array(
        [s_hat[i] - s_hat[j] for (i, j) in gradient_only_graph.edges]
    )
    np.testing.assert_allclose(differences, gradient_only_graph.weights, atol=1e-10)


def test_pagerank_returns_distribution(four_vertex_handmade_graph) -> None:
    graph, _ = four_vertex_handmade_graph
    pr = pagerank(graph)
    assert pr.shape == (graph.n_vertices,)
    np.testing.assert_allclose(pr.sum(), 1.0, atol=1e-10)
    assert (pr >= 0).all()


def test_tropical_eigenvector_runs_on_complete_graph(four_vertex_handmade_graph) -> None:
    graph, _ = four_vertex_handmade_graph
    te = tropical_eigenvector(graph)
    assert te.shape == (graph.n_vertices,)
    assert np.isfinite(te).all()


def test_three_methods_all_disagree() -> None:
    """Tran's-theorem witness: a 4-vertex flow on which HodgeRank, PageRank,
    and Tropical Eigenvector produce three **mutually distinct** rankings.

    Tran (2013, Linear Algebra and its Applications) proved that for any
    pair of these methods, comparison matrices exist making the rankings
    arbitrarily different. The weights below were found by searching with
    np.random.seed(42); we hard-code them here so the test is deterministic.

    Expected rankings (top to bottom):
        HodgeRank: B > A > D > C
        PageRank:  B > D > C > A
        Tropical:  C > D > B > A
    """
    vertices = ("A", "B", "C", "D")
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    weights = np.array([-2.65, 2.20, 0.61, 1.25, -2.88, 2.82])
    graph = DominanceGraph(vertices=vertices, edges=edges, weights=weights)

    r_h = tuple(ranks_from_scores(hodgerank(graph)).tolist())
    r_p = tuple(ranks_from_scores(pagerank(graph)).tolist())
    r_t = tuple(ranks_from_scores(tropical_eigenvector(graph)).tolist())

    assert len({r_h, r_p, r_t}) == 3, (
        f"Expected three mutually distinct rankings (Tran 2013 witness).\n"
        f"  HodgeRank ranks: {r_h}\n"
        f"  PageRank ranks:  {r_p}\n"
        f"  Tropical ranks:  {r_t}"
    )
