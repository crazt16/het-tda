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
import heapq
from dataclasses import dataclass, field

import numpy as np

INF = float("inf")


def _pop_pivot(heap):
    """smallest entry of odd multiplicity in the heap (removed), or None; pairs of equal entries cancel"""
    while heap:
        p = heapq.heappop(heap)
        if heap and heap[0] == p:
            heapq.heappop(heap)
            continue
        return p
    return None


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
    """F: Flag2.  Returns Cohomology (the same pairs, cocycles and reduced columns as the reference below).

    The same reduction, with the column that needs no work taken as it is: in a flag filtration almost every
    coboundary column arrives with a pivot (its earliest triangle) that no later column has claimed (0.4% collide on
    a 2000-point S2 v S1 v S1), so it is stored as the sorted array of its cofacets with record {k}, without building
    any set.  Colliding columns are reduced with sorted arrays (np.setxor1d)."""
    n, m = F.n, F.m
    ew, tv = F.ew, F.tv
    cob = F.edge_cofacets()

    # H^0 by union-find: the edges that kill H^0 classes are the ones that join two components in the filtration
    # order (the persistence pairs do not depend on the algorithm), and they are what clearing needs.  The coboundary
    # reduction of the vertex columns would rebuild the cut of every growing component.
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    piv0 = set()
    h0 = []
    for k, (a, b) in enumerate(zip(F.eu.tolist(), F.ev.tolist())):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            piv0.add(k)
            h0.append(Bar(0, 0.0, float(ew[k]), -1, k))
    h0 += [Bar(0, 0.0, INF, v, -1) for v in range(n) if root(v) == v]

    owner = {}   # triangle p -> edge k
    R = {}       # edge k -> reduced column (sorted triangle indices)
    V = {}       # edge k -> record (sorted edge indices)
    h1 = []
    for k in range(m - 1, -1, -1):
        if k in piv0:
            continue
        col = cob[k]
        if len(col) and int(col[0]) not in owner:      # pivot free on arrival: nothing to reduce
            p = int(col[0])
            owner[p] = k
            R[k] = col
            V[k] = np.array([k], dtype=np.int64)
            h1.append(Bar(1, float(ew[k]), float(tv[p]), k, p, V[k]))
            continue
        # a colliding column: the working column is a heap of entries with multiplicity (as in Ripser); equal entries
        # meet at the top and cancel in pairs, so the pivot comes out in O(log) instead of a scan of the column
        heap = col.tolist()           # a sorted list is a heap
        rs = {k}
        p = _pop_pivot(heap)
        while p is not None:
            o = owner.get(p)
            if o is None:
                break
            for x in R[o][1:].tolist():   # R[o][0] == p cancels the popped pivot
                heapq.heappush(heap, x)
            rs.symmetric_difference_update(V[o].tolist())
            p = _pop_pivot(heap)
        rec = np.array(sorted(rs), dtype=np.int64)
        if p is not None:
            rest, cnt = np.unique(np.asarray(heap, dtype=np.int64), return_counts=True)
            col = np.r_[np.int64(p), rest[cnt % 2 == 1]]
            owner[p] = k
            R[k] = col
            V[k] = rec
            h1.append(Bar(1, float(ew[k]), float(tv[p]), k, p, rec))
        else:
            h1.append(Bar(1, float(ew[k]), INF, k, -1, rec))

    return Cohomology(h0=h0, h1=h1, pivots=owner, reduced={p: R[k] for p, k in owner.items()})


def persistent_cohomology_reference(F):
    """F: Flag2.  Returns Cohomology.  (Plain set-based reduction; kept to check the fast one.)"""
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
