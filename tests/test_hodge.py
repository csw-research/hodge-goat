"""Tests for the discrete Hodge decomposition."""

from __future__ import annotations

import numpy as np

from src.hodge import decompose, vertex_edge_incidence, edge_triangle_boundary


def test_four_player_hand_calculation(four_vertex_handmade_graph) -> None:
    """Decomposition orthogonality and reconstruction on a 4-vertex graph."""
    graph, weights = four_vertex_handmade_graph
    d = decompose(graph)
    # Reconstruction: w = gradient + curl + harmonic.
    reconstructed = d.gradient + d.curl + d.harmonic
    np.testing.assert_allclose(reconstructed, weights, atol=1e-10)
    # Orthogonality of the three components.
    assert abs(float(np.dot(d.gradient, d.curl))) < 1e-10
    assert abs(float(np.dot(d.gradient, d.harmonic))) < 1e-10
    assert abs(float(np.dot(d.curl, d.harmonic))) < 1e-10
    # Harmonic is in the kernel of B_1 (div-free) and B_2^T (curl-free on triangles).
    B1 = vertex_edge_incidence(graph)
    B2, _ = edge_triangle_boundary(graph)
    np.testing.assert_allclose(B1 @ d.harmonic, np.zeros(graph.n_vertices), atol=1e-10)
    np.testing.assert_allclose(B2.T @ d.harmonic, np.zeros(B2.shape[1]), atol=1e-10)


def test_globally_consistent_gradient_only(gradient_only_graph) -> None:
    """A flow that *is* a gradient: I_H = 0, I_C = 0."""
    d = decompose(gradient_only_graph)
    # Curl and harmonic must be (numerically) zero.
    assert float(np.linalg.norm(d.curl)) < 1e-10
    assert float(np.linalg.norm(d.harmonic)) < 1e-10
    # Gradient reconstructs the original flow.
    np.testing.assert_allclose(d.gradient, gradient_only_graph.weights, atol=1e-10)


def test_rps_triangle_is_pure_curl(rps_triangle_graph) -> None:
    """Single rock-paper-scissors triangle: I_C > 0 and I_H = 0."""
    d = decompose(rps_triangle_graph)
    # On a single triangle there are no induced 4-cycles, so harmonic = 0.
    assert float(np.linalg.norm(d.harmonic)) < 1e-10
    # All of the flow lies in curl (no gradient either, since the flow is a
    # pure cycle and we have triangles available).
    assert float(np.linalg.norm(d.gradient)) < 1e-10
    assert float(np.linalg.norm(d.curl)) > 0.0


def test_4_cycle_no_diagonal_is_pure_harmonic(harmonic_4_cycle_graph) -> None:
    """A 4-cycle without diagonals: I_H > 0, I_C = 0.

    With no triangles in the graph, the curl subspace is {0}, so the
    cyclic flow lives entirely in the harmonic subspace.
    """
    d = decompose(harmonic_4_cycle_graph)
    assert float(np.linalg.norm(d.curl)) < 1e-10
    assert float(np.linalg.norm(d.gradient)) < 1e-10
    assert float(np.linalg.norm(d.harmonic)) > 0.0
