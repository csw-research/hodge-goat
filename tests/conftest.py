"""Shared fixtures for the test suite.

The fixtures here build small graphs by hand. They are referenced in
multiple test modules and constitute the article's smoke tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.graph import DominanceGraph


@pytest.fixture
def four_vertex_handmade_graph() -> tuple[DominanceGraph, np.ndarray]:
    """A 4-vertex complete graph with hand-chosen antisymmetric weights.

    Vertices ``0..3``. Edges in lex order: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
    Weights chosen so the flow has nonzero gradient and curl components.
    K_4 has no induced 4-cycles, so the harmonic component on this graph
    is always 0; we use the ``five_vertex_house_graph`` fixture below when
    we need a nonzero harmonic component for testing.
    """
    vertices = ("A", "B", "C", "D")
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    weights = np.array([1.0, 2.0, 3.0, 0.5, 1.5, 1.0])
    return DominanceGraph(vertices=vertices, edges=edges, weights=weights), weights


@pytest.fixture
def five_vertex_house_graph() -> tuple[DominanceGraph, np.ndarray]:
    """A 5-vertex graph with one induced 4-cycle AND one triangle.

    Vertices ``0..4``. Edges:
        4-cycle 0-1-2-3-0 (no diagonals (0,2) or (1,3))
        triangle 0-1-4 (extra vertex 4 connected to both 0 and 1)
    Generic antisymmetric weights give nonzero gradient, curl, and
    harmonic components, exactly the setting the irrationality index
    is designed for.
    """
    vertices = ("V0", "V1", "V2", "V3", "V4")
    edges = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3))
    # Generic weights: not realizable as a gradient, not a pure cycle.
    weights = np.array([2.0, 1.0, 3.0, 1.5, 2.5, 0.5])
    return DominanceGraph(vertices=vertices, edges=edges, weights=weights), weights


@pytest.fixture
def gradient_only_graph() -> DominanceGraph:
    """A 4-vertex complete graph with a flow equal to the gradient of a
    known potential ``s = (10, 7, 3, 0)``. ``B_1^T s`` then has

        w(i, j) = s[i] - s[j]

    which is globally consistent. Expected: I_H = 0, I_C = 0.
    """
    s = np.array([10.0, 7.0, 3.0, 0.0])
    vertices = ("A", "B", "C", "D")
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    weights = np.array([s[i] - s[j] for i, j in edges])
    return DominanceGraph(vertices=vertices, edges=edges, weights=weights)


@pytest.fixture
def rps_triangle_graph() -> DominanceGraph:
    """A pure 3-cycle: A beats B, B beats C, C beats A, all by the same amount.

    On a single triangle there are no induced 4-cycles, so the harmonic
    subspace is trivial. The flow lives entirely in the curl subspace:
    I_C > 0, I_H = 0.
    """
    vertices = ("A", "B", "C")
    edges = ((0, 1), (0, 2), (1, 2))
    # Stored as (i, j) with i < j. Positive means i dominates j.
    # We want A > B, B > C, C > A in our oriented sense:
    #   w(0,1) = +1  (A beats B)
    #   w(1,2) = +1  (B beats C)
    #   w(0,2) = -1  (C beats A)
    weights = np.array([+1.0, -1.0, +1.0])
    return DominanceGraph(vertices=vertices, edges=edges, weights=weights)


@pytest.fixture
def harmonic_4_cycle_graph() -> DominanceGraph:
    """A 4-cycle with no diagonals carrying the textbook harmonic 1-form.

    Vertices 0-1-2-3-0, no edges (0,2) or (1,3). The cyclic flow
    ``w(0,1) = w(1,2) = w(2,3) = w(3,0) = 1`` is globally cyclic but
    locally acyclic (there are no triangles), so it lives entirely in
    the harmonic subspace: I_H > 0, I_C = 0.
    """
    vertices = ("A", "B", "C", "D")
    edges = ((0, 1), (1, 2), (2, 3), (0, 3))
    # Cycle 0 -> 1 -> 2 -> 3 -> 0. Stored (i, j) with i < j:
    #   (0, 1) traversed 0->1 -> +1
    #   (1, 2) traversed 1->2 -> +1
    #   (2, 3) traversed 2->3 -> +1
    #   (0, 3) traversed 3->0 -> -1 because storage is (0, 3) i.e. 0->3.
    weights = np.array([+1.0, +1.0, +1.0, -1.0])
    return DominanceGraph(vertices=vertices, edges=edges, weights=weights)
