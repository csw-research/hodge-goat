"""Scalar indices and structural detectors on a Hodge-decomposed graph.

Defines the *irrationality index* ``I_H`` (the harmonic-proportion scalar
of Xu et al. 2012, P_h, renamed and reinterpreted here as the fraction of
the GOAT debate that no ranking method can resolve) and the local-cyclicity
index ``I_C``. Also exposes utilities to locate the triangles and small
cycles with the largest curl or harmonic contributions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.graph import DominanceGraph
from src.hodge import HodgeDecomposition


# ----------------------------------------------------------------------------
# Scalar indices
# ----------------------------------------------------------------------------
def irrationality_index(decomp: HodgeDecomposition) -> float:
    """Return ``I_H = ||harmonic||^2 / ||w||^2`` in the mass-weighted inner product.

    The fraction of the edge flow's squared norm carried by the harmonic
    component. ``I_H = 0`` if and only if the data is realizable as the
    gradient of some potential (plus possibly curl).
    """
    total = decomp.total_squared_norm
    if total == 0:
        return 0.0
    return decomp.squared_norm(decomp.harmonic) / total


def cyclicity_index(decomp: HodgeDecomposition) -> float:
    """Return ``I_C = ||curl||^2 / ||w||^2`` in the mass-weighted inner product."""
    total = decomp.total_squared_norm
    if total == 0:
        return 0.0
    return decomp.squared_norm(decomp.curl) / total


def rankable_fraction(decomp: HodgeDecomposition) -> float:
    """Return ``I_G = ||gradient||^2 / ||w||^2 = 1 - I_H - I_C``."""
    total = decomp.total_squared_norm
    if total == 0:
        return 1.0
    return decomp.squared_norm(decomp.gradient) / total


# ----------------------------------------------------------------------------
# Structural detectors: which triangles carry the most curl?
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TriangleContribution:
    """A 3-clique with its curl contribution to the decomposition."""

    a: int
    b: int
    c: int
    curl_value: float  # signed sum on the oriented boundary

    @property
    def curl_squared(self) -> float:
        return self.curl_value ** 2


def triangle_curls(
    graph: DominanceGraph,
    decomp: HodgeDecomposition,
) -> list[TriangleContribution]:
    """For each triangle, compute the directed sum of edge weights.

    The sum is ``w(a, b) - w(a, c) + w(b, c)``. Its absolute value is the
    curl magnitude on this triangle in the raw flow ``w``; the squared
    value, summed over all triangles up to normalization, captures the
    local rotational signal that the curl component encodes.
    """
    edge_index = {e: k for k, e in enumerate(graph.edges)}
    w = graph.weights
    out: list[TriangleContribution] = []
    for a, b, c in decomp.triangles:
        val = (
            +w[edge_index[(a, b)]]
            - w[edge_index[(a, c)]]
            + w[edge_index[(b, c)]]
        )
        out.append(TriangleContribution(a=a, b=b, c=c, curl_value=float(val)))
    out.sort(key=lambda t: t.curl_squared, reverse=True)
    return out


def top_triangle_curls(
    graph: DominanceGraph,
    decomp: HodgeDecomposition,
    n: int = 10,
) -> list[TriangleContribution]:
    """Return the ``n`` triangles with the largest |curl|."""
    return triangle_curls(graph, decomp)[:n]


# ----------------------------------------------------------------------------
# Structural detectors: harmonic-heavy 4-cycles
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class FourCycleContribution:
    """An induced 4-cycle (no diagonals) with its harmonic mass."""

    vertices: tuple[int, int, int, int]
    harmonic_value: float

    @property
    def harmonic_squared(self) -> float:
        return self.harmonic_value ** 2


def induced_4_cycles(graph: DominanceGraph) -> list[tuple[int, int, int, int]]:
    """Enumerate induced 4-cycles in the graph.

    An *induced* 4-cycle has the four cycle edges and **none** of the two
    diagonals. These are the textbook harmonic 1-forms: they cannot be
    written as the boundary of any 2-chain in the simplicial complex
    spanned by the graph's 3-cliques.

    For graphs with hundreds of vertices and tens of thousands of edges
    this enumeration can be slow; we use it on small examples and in the
    detector for named 4-cycles after restricting the vertex set.
    """
    edge_set = set(graph.edges)
    n_v = graph.n_vertices

    def has_edge(i: int, j: int) -> bool:
        return (min(i, j), max(i, j)) in edge_set

    adjacency: list[set[int]] = [set() for _ in range(n_v)]
    for i, j in graph.edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    cycles: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, ...]] = set()
    for a in range(n_v):
        for b in adjacency[a]:
            if b <= a:
                continue
            for c in adjacency[b]:
                if c == a or c <= a:
                    continue
                for d in adjacency[c] & adjacency[a]:
                    if d == b or d <= a:
                        continue
                    # Cycle a - b - c - d - a; induced means no diagonals.
                    if has_edge(a, c) or has_edge(b, d):
                        continue
                    canonical = tuple(sorted((a, b, c, d)))
                    if canonical in seen:
                        continue
                    seen.add(canonical)
                    cycles.append((a, b, c, d))
    return cycles


def four_cycle_harmonic_mass(
    graph: DominanceGraph,
    decomp: HodgeDecomposition,
    cycle: tuple[int, int, int, int],
) -> float:
    """Signed sum of the harmonic component around the cycle ``a-b-c-d-a``."""
    a, b, c, d = cycle
    edge_index = {e: k for k, e in enumerate(graph.edges)}

    def edge_signed(i: int, j: int) -> float:
        key = (min(i, j), max(i, j))
        idx = edge_index[key]
        # If we traverse i -> j and stored as (i, j), sign is +; reversed is -.
        return decomp.harmonic[idx] if key == (i, j) else -decomp.harmonic[idx]

    return float(
        edge_signed(a, b) + edge_signed(b, c) + edge_signed(c, d) + edge_signed(d, a)
    )


def top_harmonic_4_cycles(
    graph: DominanceGraph,
    decomp: HodgeDecomposition,
    n: int = 10,
) -> list[FourCycleContribution]:
    """Return the ``n`` induced 4-cycles with the largest |harmonic mass|."""
    cycles = induced_4_cycles(graph)
    contribs = [
        FourCycleContribution(
            vertices=cycle,
            harmonic_value=four_cycle_harmonic_mass(graph, decomp, cycle),
        )
        for cycle in cycles
    ]
    contribs.sort(key=lambda c: c.harmonic_squared, reverse=True)
    return contribs[:n]


__all__ = [
    "irrationality_index",
    "cyclicity_index",
    "rankable_fraction",
    "TriangleContribution",
    "triangle_curls",
    "top_triangle_curls",
    "FourCycleContribution",
    "induced_4_cycles",
    "four_cycle_harmonic_mass",
    "top_harmonic_4_cycles",
]
