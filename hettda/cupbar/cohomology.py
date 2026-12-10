"""Persistent cohomology H^0, H^1 over F2 with representative cocycles.

Coboundary reduction in the anti-transpose order (columns from the last simplex to the first, pivot = the earliest
cofacet), as in Ripser, with clearing from H^0 to H^1.  For a pair (edge k, triangle p) the column's reduction record
V_k = {k} + (later edges) is a representative cocycle of the bar [w(k), w(p)):
  * delta V_k = R_k has its earliest triangle at p, so V_k restricted to the filtration is a cocycle before p;
  * V_k vanishes before k, and its class is nonzero on [w(k), w(p)).
An unpaired positive edge gives an essential bar with a cocycle V_k on the whole complex.

The reduced columns R_k (pivot p) are also kept: restricted to the subcomplex before any triangle they span the
coboundaries B^2 of that subcomplex (cupbar.cup uses this to test products for triviality).
"""
from dataclasses import dataclass, field

import numpy as np

INF = float("inf")


@dataclass
class Bar:
    dim: int
    birth: float
    death: float
    birth_simplex: int            # vertex (H0) or edge index (H1)
    death_simplex: int            # edge index (H0) or triangle index (H1); -1: essential
    cocycle: np.ndarray = field(default=None, repr=False)  # H1: sorted edge indices of a representative

    @property
    def persistence(self):
        return self.death - self.birth


@dataclass
class Cohomology:
    h0: list
    h1: list                      # every H1 pair, zero-length ones included
    pivots: dict                  # triangle p -> edge k (the reduced column of k has pivot p)
    reduced: dict                 # triangle p -> sorted list of the reduced column R_k (triangle indices)


def persistent_cohomology(F):
    """F: Flag2.  Returns Cohomology."""
    n, m = F.n, F.m
    ew, tv = F.ew, F.tv
    vcob = F.vertex_cofacets()
    cob = F.edge_cofacets()

    # H^0: columns vertices (last first), rows edges, pivot = earliest edge
    piv0 = {}
    h0 = []
    for v in range(n - 1, -1, -1):
        col = set(vcob[v].tolist())
        while col:
            p = min(col)
            r = piv0.get(p)
            if r is None:
                break
            col ^= r
        if col:
            p = min(col)
            piv0[p] = col
            h0.append(Bar(0, 0.0, float(ew[p]), v, p))
        else:
            h0.append(Bar(0, 0.0, INF, v, -1))

    # H^1: columns edges (last first; edges that killed an H^0 class are cleared), rows triangles
    piv1 = {}  # p -> (k, R set, V set)
    h1 = []
    for k in range(m - 1, -1, -1):
        if k in piv0:
            continue
        col = set(cob[k].tolist())
        V = {k}
        while col:
            p = min(col)
            ent = piv1.get(p)
            if ent is None:
                break
            col ^= ent[1]
            V ^= ent[2]
        if col:
            p = min(col)
            piv1[p] = (k, col, V)
            h1.append(Bar(1, float(ew[k]), float(tv[p]), k, p, np.array(sorted(V), dtype=np.int64)))
        else:
            h1.append(Bar(1, float(ew[k]), INF, k, -1, np.array(sorted(V), dtype=np.int64)))

    pivots = {p: e[0] for p, e in piv1.items()}
    reduced = {p: sorted(e[1]) for p, e in piv1.items()}
    return Cohomology(h0=h0, h1=h1, pivots=pivots, reduced=reduced)
