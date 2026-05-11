"""Tests for the irrationality index I_H and its invariance properties."""

from __future__ import annotations

import numpy as np

from src.graph import DominanceGraph
from src.hodge import decompose
from src.indices import cyclicity_index, irrationality_index


def _rescale(graph: DominanceGraph, scalar: float) -> DominanceGraph:
    return DominanceGraph(
        vertices=graph.vertices,
        edges=graph.edges,
        weights=scalar * graph.weights,
    )


def _monotone_power(graph: DominanceGraph, p: float) -> DominanceGraph:
    """Apply ``w -> sign(w) * |w|^p`` to every edge weight."""
    w = graph.weights
    new = np.sign(w) * (np.abs(w) ** p)
    return DominanceGraph(vertices=graph.vertices, edges=graph.edges, weights=new)


def test_affine_invariance_of_I_H(five_vertex_house_graph) -> None:
    """``I_H`` is invariant under positive scalar multiplication of the edge flow.

    For ``a > 0``, ``w' = a w`` produces ``||harmonic'||^2 / ||w'||^2 =
    (a^2 ||harmonic||^2) / (a^2 ||w||^2) = I_H``.
    """
    graph, _ = five_vertex_house_graph
    baseline = irrationality_index(decompose(graph))
    # Sanity: the fixture is constructed to have a nonzero harmonic component.
    assert baseline > 1e-8
    for scalar in (0.5, 2.0, 10.0):
        scaled = _rescale(graph, scalar)
        rescaled = irrationality_index(decompose(scaled))
        np.testing.assert_allclose(rescaled, baseline, atol=1e-10)


def test_monotone_transformation_changes_I_H(five_vertex_house_graph) -> None:
    """``I_H`` is **not** invariant under ``w -> sign(w) * |w|^p`` for ``p != 1``.

    This is the counterexample that justifies the framing: ``I_H`` respects
    the linear structure of the edge flow, not arbitrary monotone rescalings.
    """
    graph, _ = five_vertex_house_graph
    baseline = irrationality_index(decompose(graph))
    transformed = _monotone_power(graph, p=2.0)
    transformed_index = irrationality_index(decompose(transformed))
    assert abs(transformed_index - baseline) > 1e-6


def test_pure_RPS_triangle_index_signature(rps_triangle_graph) -> None:
    """Single triangle: I_C > 0 and I_H = 0 (signed test on the indices)."""
    d = decompose(rps_triangle_graph)
    assert irrationality_index(d) < 1e-12
    assert cyclicity_index(d) > 0.0


def test_pure_4_cycle_index_signature(harmonic_4_cycle_graph) -> None:
    """4-cycle without diagonals: I_H > 0 and I_C = 0."""
    d = decompose(harmonic_4_cycle_graph)
    assert irrationality_index(d) > 0.0
    assert cyclicity_index(d) < 1e-12
