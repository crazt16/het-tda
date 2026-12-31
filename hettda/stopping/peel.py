"""A threshold for permanent strong collapse of the whole flag complex.
Every edge weight is tested on the original vertex set or an induced subset.
The exact method minimizes the radius among *fixed* deletion sequences to one vertex.
"""

import ctypes as C
from math import inf
import numpy as np
from .quick import _library
from .graph import Cut, as_graph, check_degree, no_cut


def _reference(D, radial, tries):
    """Small, independent NumPy reference. Exact search here takes O(n^4)."""
    n = len(D)
    order = np.arange(n)
    if radial:
        center = int(D.max(axis=1).argmin())
        if not np.isfinite(D[center]).all():
            return [], [], []
        order = np.argsort(-D[center, :], kind="stable")
        order = np.r_[order[order != center], center]
        B = D[np.ix_(order, order)]
    V, U, T = [], [], []
    r = 0.0
    for step in range(n - 1):
        if radial:
            v = step
            a = B[v, v + 1 : -1]
            q = min(tries, len(a))
            ids = np.argpartition(a, q - 1)[:q] + v + 1 if q else []
            candidates = np.asarray([*ids, n - 1], int)
            A = B[candidates, step:]
            costs = np.where(A > B[v, step:], A, 0.0).max(axis=1)
            idx = costs.argmin()
            u, delta = candidates[idx], costs[idx]
        else:
            B = D[np.ix_(order, order)]
            choices = []
            for i in range(len(order)):
                costs = np.where(B[i] > B, B[i], 0.0).max(axis=1)
                costs[i] = inf
                j = costs.argmin()
                choices.append((costs[j], i, j))
            delta, u, v = min(choices)
            if not np.isfinite(delta):
                break
        V.append(int(order[v]))
        U.append(int(order[u]))
        r = max(r, float(delta))
        T.append(r)
        if not radial:
            order = np.delete(order, v)
    return V, U, T


def sequence(g, radial=False, tries=8, *, native=True):
    d = np.ascontiguousarray(g.table(), dtype=np.float64)
    lib = _library() if native else None
    if lib is None or not hasattr(lib, "het_peel"):
        if not radial and g.n > 128:
            raise ValueError("build the native sweep for n>128")
        return _reference(d, radial, tries)
    if not 2 <= g.n <= 4096:
        raise ValueError("native sweep requires 2..4096 vertices")
    I = C.POINTER(C.c_int)
    F = C.POINTER(C.c_double)
    f = lib.het_peel
    f.argtypes = [C.c_int, F, C.c_int, C.c_int, I, I, F]
    f.restype = C.c_int
    V, U, T = np.empty(g.n, np.int32), np.empty(g.n, np.int32), np.empty(g.n)
    m = f(
        g.n,
        d.ctypes.data_as(F),
        int(radial),
        tries,
        V.ctypes.data_as(I),
        U.ctypes.data_as(I),
        T.ctypes.data_as(F),
    )
    if m < 0 or m >= g.n:
        raise ArithmeticError("invalid result of the domination sweep")
    return V[:m].tolist(), U[:m].tolist(), T[:m].tolist()


def dismantle(graph, k, *, radial=False, tries=8, dense_limit=2048, native=True):
    """Find a common order of vertex dominations valid at every later radius.
    The radial heuristic is faster and might stop later. The exact method uses
    at most O(n^3) comparisons, O(n^2) space, with the native library.
    """
    check_degree(k)
    g = as_graph(graph)
    n = g.n
    if not isinstance(tries, int) or not 1 <= tries <= 128:
        raise ValueError("use 1..128 candidates")
    if n < 2:
        return g.cone(k)
    if n > min(dense_limit, 4096):
        return no_cut(n, k, "domination vertex budget")
    if not radial and n > 128 and (not native or not hasattr(_library(), "het_peel")):
        return no_cut(n, k, "build the native library for the exact sweep on n>128")
    if not radial and native and n >= 96 and hasattr(_library(), "het_peel"):
        # A common deletion order forces connectivity. If an actual order
        # works at the first edge weight, no earlier order is possible.
        v, u, t = sequence(g, True, tries)
        if len(v) == n - 1 and t[-1] <= g.w.min(initial=inf):
            return Cut(t[-1], "dismantle", k, n, dict(removed=v, into=u, lower_bound="first edge"), True)
    v, u, t = sequence(g, radial, tries, native=native)
    if len(v) < n - 1:
        return no_cut(n, k, "no finite complete domination order", removed=len(v))
    return Cut(t[-1], "radial" if radial else "dismantle", k, n, dict(removed=v, into=u), earliest=not radial)


def verify_sequence(graph, t, removed, into, *, require_point=True):
    """Check a proof explicitly with row comparisons, independent of the search."""
    g = as_graph(graph)
    n = g.n
    r = len(removed)
    if r != len(into) or r >= n or (require_point and r != n - 1) or not np.isfinite(t) or t < 0:
        return False
    if not all(isinstance(a, (int, np.integer)) and 0 <= a < n for seq in (removed, into) for a in seq):
        return False
    if len(set(removed)) != r:
        return False
    V, U = np.asarray(removed, dtype=int), np.asarray(into, dtype=int)
    pos = np.full(n, r, dtype=int)
    pos[V] = np.arange(r)
    if np.any(pos[U] <= np.arange(r)):
        return False
    D = g.table()
    for i in range(0, r, 96):
        sl = slice(i, i + 96)
        active = pos[None, :] >= pos[V[sl], None]
        if np.any(active & (D[U[sl]] > np.maximum(t, D[V[sl]]))):
            return False
    return True
