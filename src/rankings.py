"""Three pairwise-comparison ranking methods on a dominance graph.

The article runs all three on each of ``G_peak`` and ``G_career``:

- **HodgeRank** is the gradient component of the Hodge decomposition; the
  vertex potential ``s`` is the L^2-optimal global ranking. Already
  exposed via ``src.hodge.decompose``; this module wraps it.
- **PageRank** treats positive dominance as a directed edge from the loser
  to the winner. Equivalent to Saaty's principal-eigenvector ranking on a
  reciprocal comparison matrix.
- **TropicalRank** is the tropical (max-plus) eigenvector of the
  comparison matrix; equivalent to Cuninghame-Green's eigenvalue
  construction.

Tran (2013) proves these three methods can produce *arbitrarily different
rankings*. We use that fact as the article's "checkerboard" rhetorical
device in Section 1, and we observe it empirically in the real data.
"""

from __future__ import annotations

import numpy as np

from src.graph import DominanceGraph
from src.hodge import decompose


# ----------------------------------------------------------------------------
# HodgeRank
# ----------------------------------------------------------------------------
def hodgerank(graph: DominanceGraph) -> np.ndarray:
    """Return the HodgeRank potential ``s`` for the given graph.

    A thin wrapper around ``src.hodge.decompose`` exposed for symmetry
    with ``pagerank`` and ``tropical_eigenvector``. The returned array is
    indexed by ``graph.vertices``.
    """
    return decompose(graph).potential


# ----------------------------------------------------------------------------
# PageRank (positive-flow directed graph)
# ----------------------------------------------------------------------------
def pagerank(
    graph: DominanceGraph,
    *,
    damping: float = 0.85,
    max_iter: int = 200,
    tol: float = 1.0e-9,
) -> np.ndarray:
    """Return the PageRank score vector aligned to ``graph.vertices``.

    The directed adjacency is built from positive flow: for each edge
    ``(i, j)`` with ``w(i, j) > 0`` we add a directed edge ``j -> i``
    with weight ``w(i, j)`` (mass flows from the loser to the winner,
    so higher PageRank corresponds to greater dominance, consistent
    with the article's sign convention). Edges with ``w == 0`` are
    omitted; negative ``w(i, j)`` adds an ``i -> j`` edge with weight
    ``|w|``.

    Parameters
    ----------
    graph : DominanceGraph
    damping : float
        PageRank damping factor.
    max_iter, tol : int, float
        Power-iteration controls.

    Returns
    -------
    numpy.ndarray, shape ``(graph.n_vertices,)``
        Stationary distribution. Entries sum to 1.
    """
    n = graph.n_vertices
    # Out-link weight matrix: M[u, v] = weight of u -> v.
    M = np.zeros((n, n), dtype=float)
    for (i, j), w_ij in zip(graph.edges, graph.weights):
        if w_ij > 0:
            # j -> i with magnitude w_ij.
            M[j, i] += w_ij
        elif w_ij < 0:
            M[i, j] += -w_ij
        # Zero weight: no edge.
    # Column-normalize transition matrix (out-edges of each vertex sum to 1).
    out_sums = M.sum(axis=1)
    # Dangling vertices (no positive outgoing weight) distribute mass uniformly.
    dangling = out_sums == 0
    transition = np.zeros_like(M)
    nonzero = ~dangling
    transition[nonzero] = M[nonzero] / out_sums[nonzero, None]
    transition[dangling] = 1.0 / n

    rank = np.full(n, 1.0 / n)
    teleport = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = damping * (transition.T @ rank) + (1.0 - damping) * teleport
        if float(np.abs(new - rank).sum()) < tol:
            rank = new
            break
        rank = new
    return rank


# ----------------------------------------------------------------------------
# Tropical eigenvector
# ----------------------------------------------------------------------------
def _tropical_matrix(graph: DominanceGraph) -> np.ndarray:
    """Build the max-plus comparison matrix ``A`` from a dominance graph.

    ``A[i, j]`` is the dominance of ``i`` over ``j``: stored ``w(i, j)``
    when ``i < j`` and ``-w(j, i)`` when ``i > j``. Diagonal is 0.
    Missing edges are ``-inf`` (the max-plus zero).
    """
    n = graph.n_vertices
    A = np.full((n, n), -np.inf, dtype=float)
    np.fill_diagonal(A, 0.0)
    for (i, j), w_ij in zip(graph.edges, graph.weights):
        A[i, j] = w_ij
        A[j, i] = -w_ij
    return A


def _max_plus_power(A: np.ndarray, k: int) -> np.ndarray:
    """Compute ``A^{(k)}`` in the max-plus semiring (matrix exponent by k).

    Uses repeated max-plus multiplication. Used for small k (k = n).
    """
    n = A.shape[0]
    result = A.copy()
    for _ in range(k - 1):
        # Max-plus multiplication: (M * N)[i, j] = max_k M[i, k] + N[k, j].
        # Broadcast: shape (n, n, 1) + (1, n, n) -> (n, n, n), then max over k.
        result = (result[:, :, None] + A[None, :, :]).max(axis=1)
    return result


def tropical_eigenvector(graph: DominanceGraph) -> np.ndarray:
    """Return the tropical (max-plus) eigenvector score for each vertex.

    Computes the max-plus matrix ``A^*`` truncated at ``n`` powers,
    extracts a critical column, and returns it as the score vector.
    This is the standard Cuninghame-Green construction for the
    Perron-like tropical eigenvector. Scores are returned aligned to
    ``graph.vertices``; larger means more dominant.

    Implementation: ~30 lines of NumPy. No external tropical library.
    """
    n = graph.n_vertices
    A = _tropical_matrix(graph)
    # The tropical eigenvalue lambda is the maximum cycle mean of A. For
    # ranking it is enough to compute A_lambda = A - lambda * J and then
    # the closure A_lambda^* = max_{k=1..n} A_lambda^{(k)}. The columns
    # of A_lambda^* corresponding to critical vertices give the
    # eigenvector (Cuninghame-Green).
    #
    # We compute lambda as the max over k of (trace_kth(A) / k), where
    # trace_kth is the max-plus trace of A^k, i.e. max_i A^{(k)}[i, i].
    powers = [A]
    for k in range(2, n + 1):
        powers.append((powers[-1][:, :, None] + A[None, :, :]).max(axis=1))
    trace_means = []
    for k in range(1, n + 1):
        diag = np.diag(powers[k - 1])
        finite = diag[np.isfinite(diag)]
        if finite.size == 0:
            trace_means.append(-np.inf)
        else:
            trace_means.append(float(finite.max()) / k)
    lam = max(trace_means)
    if not np.isfinite(lam):
        # Degenerate graph (no cycles): fall back to a normalized indegree.
        return -np.array([np.nanmax(A[:, j]) for j in range(n)], dtype=float)

    A_lam = A - lam
    np.fill_diagonal(A_lam, 0.0)
    # Closure: max over k from 1 to n of (A_lam)^k. We approximate by
    # repeated max-plus self-multiplication.
    closure = A_lam.copy()
    current = A_lam.copy()
    for _ in range(n):
        current = (current[:, :, None] + A_lam[None, :, :]).max(axis=1)
        closure = np.maximum(closure, current)
        np.fill_diagonal(closure, 0.0)
    # A critical vertex is one whose closure diagonal is 0 (i.e., lies on a
    # critical cycle). The eigenvector is any such column.
    critical = np.where(np.isclose(np.diag(closure), 0.0))[0]
    if critical.size == 0:
        # Numerical fallback: pick the column with the largest finite values.
        column_max = np.array(
            [closure[:, j][np.isfinite(closure[:, j])].max()
             if np.isfinite(closure[:, j]).any() else -np.inf
             for j in range(n)]
        )
        chosen = int(np.argmax(column_max))
    else:
        chosen = int(critical[0])
    eig = closure[:, chosen].copy()
    eig[~np.isfinite(eig)] = eig[np.isfinite(eig)].min() - 1.0 if np.isfinite(eig).any() else 0.0
    return eig


# ----------------------------------------------------------------------------
# Helper: ranks from scores (high score -> rank 0)
# ----------------------------------------------------------------------------
def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Return integer ranks (0 = highest) corresponding to a score vector."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    return ranks


__all__ = [
    "hodgerank",
    "pagerank",
    "tropical_eigenvector",
    "ranks_from_scores",
]
