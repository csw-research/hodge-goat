"""Discrete Hodge decomposition of an antisymmetric edge flow on a graph.

Given a graph G = (V, E) and an antisymmetric edge function w on E (identified
with a vector in R^|E|), the discrete Hodge decomposition writes

    w = B_1^T s   +   B_2 phi   +   h

where
    - ``B_1^T s`` is the **gradient** of a vertex potential s: V -> R
      (the L^2-optimal global ranking; HodgeRank),
    - ``B_2 phi`` is the **curl** component, supported on triangles,
    - ``h`` is **harmonic**: B_1 h = 0 and B_2^T h = 0.

The three components are mutually orthogonal in the standard edge-space
inner product. See Jiang, Lim, Yao, Ye (2011), Math. Program. 127.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

from src.graph import DominanceGraph


# ----------------------------------------------------------------------------
# Combinatorial boundary operators
# ----------------------------------------------------------------------------
def vertex_edge_incidence(graph: DominanceGraph) -> sp.csr_matrix:
    """Return ``B_1``, the |V| x |E| signed vertex-edge incidence matrix.

    With our convention (each edge ``e = (i, j)`` stored once with ``i < j``,
    edge weight ``w(i, j)`` positive when ``i`` dominates ``j``), the column
    for edge ``e = (i, j)`` has ``-1`` at row ``i`` (the source) and ``+1``
    at row ``j`` (the sink). Then for a vertex potential ``s``,

        (B_1^T s)[(i, j)] = s[j] - s[i]   (the "drop" along the edge)

    Concretely: a positive weight ``w(i, j)`` means ``i`` dominates ``j``,
    so in a globally consistent ranking we expect ``s[i] > s[j]``, i.e.
    ``s[j] - s[i] < 0``. Therefore HodgeRank's potential ``s`` solves

        min_s ||(-B_1^T) s - w||^2  =  min_s ||B_1^T s - (-w)||^2,

    or equivalently we negate the convention by working with ``-w`` against
    ``B_1^T``. We avoid the sign juggling by defining the **dominance
    Laplacian** approach below: ``s = argmin ||B_1_dom^T s - w||^2`` where
    ``B_1_dom`` has ``+1`` at the source and ``-1`` at the sink.

    This function returns the **dominance** convention: column for edge
    (i, j) has ``+1`` at row i, ``-1`` at row j. Then ``(B_1^T s)[(i,j)] =
    s[i] - s[j]``, which is positive exactly when i dominates j, matching
    the sign of ``w``.
    """
    n_v = graph.n_vertices
    n_e = graph.n_edges
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for k, (i, j) in enumerate(graph.edges):
        rows.extend([i, j])
        cols.extend([k, k])
        data.extend([+1.0, -1.0])
    return sp.csr_matrix((data, (rows, cols)), shape=(n_v, n_e))


def triangles_from_edges(graph: DominanceGraph) -> list[tuple[int, int, int]]:
    """Return all 3-cliques of the graph as sorted index triples.

    A triangle is a triple ``(a, b, c)`` with ``a < b < c`` such that all
    three edges ``(a, b)``, ``(a, c)``, ``(b, c)`` are present.
    """
    edge_set = set(graph.edges)
    n_v = graph.n_vertices
    adjacency: list[set[int]] = [set() for _ in range(n_v)]
    for i, j in graph.edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    triangles: list[tuple[int, int, int]] = []
    for a in range(n_v):
        # Iterate neighbours b > a.
        for b in sorted(x for x in adjacency[a] if x > a):
            # c > b, neighbour of both a and b.
            common = adjacency[a] & adjacency[b]
            for c in sorted(x for x in common if x > b):
                if (a, b) in edge_set and (a, c) in edge_set and (b, c) in edge_set:
                    triangles.append((a, b, c))
    return triangles


def edge_triangle_boundary(
    graph: DominanceGraph,
    triangles: list[tuple[int, int, int]] | None = None,
) -> tuple[sp.csr_matrix, list[tuple[int, int, int]]]:
    """Return ``B_2``, the |E| x |T| signed edge-triangle boundary matrix.

    With the edge orientation ``i -> j`` for stored edge ``(i, j)`` (i < j),
    the column of B_2 for triangle ``(a, b, c)`` (a < b < c) has:

        + 1 on edge (a, b),
        - 1 on edge (a, c),
        + 1 on edge (b, c).

    These signs are the boundary of the 2-simplex ``[a, b, c]`` in the
    standard simplicial chain complex, restricted to its 1-skeleton.
    """
    if triangles is None:
        triangles = triangles_from_edges(graph)
    edge_index = {e: k for k, e in enumerate(graph.edges)}
    n_e = graph.n_edges
    n_t = len(triangles)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for t_idx, (a, b, c) in enumerate(triangles):
        rows.append(edge_index[(a, b)])
        cols.append(t_idx)
        data.append(+1.0)
        rows.append(edge_index[(a, c)])
        cols.append(t_idx)
        data.append(-1.0)
        rows.append(edge_index[(b, c)])
        cols.append(t_idx)
        data.append(+1.0)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_e, n_t)), triangles


# ----------------------------------------------------------------------------
# Decomposition
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class HodgeDecomposition:
    """The three orthogonal components of an edge flow on a graph.

    Attributes
    ----------
    potential : numpy.ndarray, shape (|V|,)
        Vertex potential ``s`` whose gradient is the gradient component of
        the flow. This is the HodgeRank.
    gradient : numpy.ndarray, shape (|E|,)
        Gradient component ``B_1^T s``.
    curl : numpy.ndarray, shape (|E|,)
        Curl component ``B_2 phi``.
    harmonic : numpy.ndarray, shape (|E|,)
        Harmonic remainder. By construction, ``B_1 @ (mass * harmonic)`` is 0
        (up to numerical tolerance) and ``B_2.T @ (mass * harmonic)`` is 0,
        i.e. the harmonic component is in the kernels of the **weighted**
        boundary operators.
    triangles : list of (int, int, int)
        The 3-cliques used to define the curl operator, in canonical order.
    mass : numpy.ndarray, shape (|E|,)
        Edge mass used as the inner product weight. ``mass = ones`` recovers
        the unweighted setup.
    """

    potential: np.ndarray
    gradient: np.ndarray
    curl: np.ndarray
    harmonic: np.ndarray
    triangles: list[tuple[int, int, int]]
    mass: np.ndarray

    def squared_norm(self, x: np.ndarray) -> float:
        """Return the mass-weighted squared norm of an edge vector."""
        return float(np.sum(self.mass * x * x))

    @property
    def total_squared_norm(self) -> float:
        """Mass-weighted ``||w||^2 = ||gradient||^2 + ||curl||^2 + ||harmonic||^2``."""
        return (
            self.squared_norm(self.gradient)
            + self.squared_norm(self.curl)
            + self.squared_norm(self.harmonic)
        )


def decompose(graph: DominanceGraph) -> HodgeDecomposition:
    """Hodge-decompose the edge flow ``graph.weights`` in the mass-weighted
    inner product ``<x, y>_W = sum_e mass_e * x_e * y_e``.

    Two weighted least-squares solves are performed:

    1. ``s = argmin sum_e mass_e (B_1^T s - w)_e^2``    (weighted HodgeRank)
    2. ``phi = argmin sum_e mass_e (B_2 phi - r)_e^2``  where ``r = w - B_1^T s``

    The harmonic remainder is ``h = r - B_2 phi``. The three components are
    orthogonal in the mass-weighted inner product. For ``mass`` all-ones,
    this reduces to the unweighted decomposition of Jiang, Lim, Yao, Ye
    (2011). The weighting captures the "longevity bonus" on the career
    graph: edges backed by more overlapping minutes carry more weight in
    the least-squares fit.
    """
    w = graph.weights
    n_e = graph.n_edges
    mass = graph.mass
    sqrt_mass = np.sqrt(mass)
    W_sqrt = sp.diags(sqrt_mass)

    B1 = vertex_edge_incidence(graph)
    # Weighted least-squares: solve B_1^T s = w in the W-weighted norm by
    # multiplying both the design matrix and the target by W^{1/2}.
    A1 = W_sqrt @ B1.T
    b1 = sqrt_mass * w
    result = lsqr(A1, b1, atol=1e-12, btol=1e-12, iter_lim=10 * (graph.n_vertices + 1))
    s = result[0]
    gradient = B1.T @ s
    residual = w - gradient

    B2, triangles = edge_triangle_boundary(graph)
    if B2.shape[1] == 0:
        curl = np.zeros(n_e)
        harmonic = residual
    else:
        A2 = W_sqrt @ B2
        b2 = sqrt_mass * residual
        result2 = lsqr(A2, b2, atol=1e-12, btol=1e-12, iter_lim=10 * (B2.shape[1] + 1))
        phi = result2[0]
        curl = np.asarray(B2 @ phi).ravel()
        harmonic = residual - curl

    return HodgeDecomposition(
        potential=s,
        gradient=gradient,
        curl=curl,
        harmonic=harmonic,
        triangles=triangles,
        mass=mass,
    )


__all__ = [
    "HodgeDecomposition",
    "decompose",
    "vertex_edge_incidence",
    "edge_triangle_boundary",
    "triangles_from_edges",
]
