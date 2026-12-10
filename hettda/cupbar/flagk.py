"""Flag (clique) filtration up to any dimension, and its persistent cohomology over F2 in every degree.

FlagK(n, rows, cols, vals, top): the simplices of dimensions 0..top of the flag complex of a weighted graph.  Vertices
enter at 0, a simplex at its longest edge.  Within a dimension the simplices are numbered in the order (value, vertex
tuple); the simplex-wise filtration is (value, dimension, number), so every face comes before its cofaces and the
simplices with value <= t form a prefix of every dimension's list.

Lookups.  A d-simplex (v0 < ... < vd) is keyed by (number of its face v0..v(d-1)) * n + vd, so a vertex tuple is found
with d binary searches (no limit on n or d).

Cohomology (persistent_cohomology_k).  Degree 0 by union-find; degree d >= 1 by the coboundary reduction in the
anti-transpose order (columns from the last d-simplex to the first, pivot = the earliest cofacet), with clearing: the
d-simplices that are pivots in degree d-1 are skipped (their columns reduce to zero).  For a pair (sigma, tau) the
column's record V = {sigma} + (later d-simplices) is a representative cocycle of the bar [value(sigma), value(tau)):
delta V = R has its earliest cofacet at tau, so V is a cocycle on every prefix before tau, and V vanishes before
sigma.  The reduced columns R of degree d, restricted to a prefix, are an echelon basis of the coboundaries B^(d+1) of
that prefix (pivots distinct, records unitriangular), as in cupbar.cohomology for d = 1.
"""
import ctypes
import heapq
import os
from dataclasses import dataclass, field

import numpy as np

INF = float("inf")
_C = None


def _clib():
    """het/libhetcyc's coch_reduce (the column reduction in C++), or None (pure Python then)"""
    global _C
    if _C is None:
        _C = False
        try:
            from .het_bridge import load_hetpy
            hp = load_hetpy()
            path = hp.lib_path("libhetcyc")
            if os.path.exists(path) and os.environ.get("CUPBAR_PURE_PYTHON", "0") == "0":
                lib = ctypes.CDLL(path)
                if hasattr(lib, "coch_reduce"):
                    P = ctypes.POINTER(ctypes.c_longlong)
                    lib.coch_reduce.restype = ctypes.c_void_p
                    lib.coch_reduce.argtypes = [ctypes.c_longlong, ctypes.c_longlong, P, P,
                                                ctypes.POINTER(ctypes.c_ubyte)]
                    lib.coch_nnz.restype = ctypes.c_longlong
                    lib.coch_nnz.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    lib.coch_fetch.restype = None
                    lib.coch_fetch.argtypes = [ctypes.c_void_p, P, P, P, P, P]
                    lib.coch_free.restype = None
                    lib.coch_free.argtypes = [ctypes.c_void_p]
                    _C = lib
        except Exception:  # noqa: BLE001  (no HET library: pure Python)
            _C = False
    return _C or None


class _Owner:
    """pivot row -> column, backed by an array (-1: none); the dict-like part the engines use"""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def get(self, p, default=None):
        k = self.a[p]
        return default if k < 0 else int(k)

    def __contains__(self, p):
        return p < len(self.a) and self.a[p] >= 0

    def __len__(self):
        return int((self.a >= 0).sum())

    def items(self):
        ps = np.flatnonzero(self.a >= 0)
        return zip(ps.tolist(), self.a[ps].tolist())


class _CSR:
    """key -> slice of a CSR (rows by column number); with an _Owner, keyed by pivot row instead"""
    __slots__ = ("ptr", "idx", "owner")

    def __init__(self, ptr, idx, owner=None):
        self.ptr, self.idx, self.owner = ptr, idx, owner

    def __getitem__(self, key):
        k = key if self.owner is None else self.owner.a[key]
        return self.idx[self.ptr[k]:self.ptr[k + 1]]

    def get(self, key, default=None):
        if self.owner is not None and self.owner.a[key] < 0:
            return default
        return self[key]


class TooLarge(ValueError):
    """the skeleton would have more simplices (or extension candidates) than the budget"""


class FlagK:
    def __init__(self, n, rows, cols, vals, top, budget=60_000_000):
        r = np.asarray(rows, dtype=np.int64).ravel()
        c = np.asarray(cols, dtype=np.int64).ravel()
        w = np.asarray(vals, dtype=np.float64).ravel()
        if not (len(r) == len(c) == len(w)):
            raise ValueError("rows, cols, vals: one entry per edge")
        if len(r) and (min(r.min(), c.min()) < 0 or max(r.max(), c.max()) >= n or (r == c).any()):
            raise ValueError("edges: vertices in 0..n-1, no loops")
        if len(w) and (not np.isfinite(w).all() or w.min() < 0):
            raise ValueError("edge values: finite and >= 0")
        if top < 1:
            raise ValueError("top >= 1")
        n = int(n)
        lo, hi = np.minimum(r, c), np.maximum(r, c)
        o = np.lexsort((hi, lo, w))
        lo, hi, w = lo[o], hi[o], w[o]
        key = lo * n + hi
        if len(key) > 1 and len(np.unique(key)) != len(key):
            raise ValueError("edges: every pair at most once")
        self.n, self.top = n, int(top)
        self.budget = int(budget)
        self.S = [np.arange(n, dtype=np.int64)[:, None], np.c_[lo, hi]]
        self.v = [np.zeros(n), w]
        ko = np.argsort(key, kind="stable")
        self._keys = [np.arange(n, dtype=np.int64), key[ko]]
        self._kperm = [np.arange(n, dtype=np.int64), ko.astype(np.int64)]
        # upper neighbours (CSR, sorted) for the clique extension
        oo = np.lexsort((hi, lo))
        self._ulo, self._uhi = lo[oo], hi[oo]
        self._uptr = np.searchsorted(self._ulo, np.arange(n + 1))
        for d in range(1, self.top):
            self._extend(d)
        self._cof = {}

    # ---- construction
    def _extend(self, d):
        """the (d+1)-simplices from the d-simplices: append a vertex w > last, adjacent to every vertex"""
        n = self.n
        S, val = self.S[d], self.v[d]
        last = S[:, -1]
        st, en = self._uptr[last], self._uptr[last + 1]
        ln = en - st
        tot = int(ln.sum())
        if tot == 0:
            self.S.append(np.zeros((0, d + 2), np.int64))
            self.v.append(np.zeros(0))
            self._keys.append(np.zeros(0, np.int64))
            self._kperm.append(np.zeros(0, np.int64))
            return
        if tot > self.budget:
            raise TooLarge(f"{d + 1}-simplices: {tot:,} candidates (budget {self.budget:,}); "
                           "lower the threshold or subsample")
        rep = np.repeat(np.arange(len(S)), ln)
        wv = self._uhi[np.repeat(st - np.concatenate(([0], np.cumsum(ln)[:-1])), ln) + np.arange(tot)]
        ok = np.ones(tot, bool)
        nv = val[rep].copy()
        ekeys, eperm, ew = self._keys[1], self._kperm[1], self.v[1]
        for j in range(d + 1):           # the edges (S[j], w), j = 0..d (the last one exists: w is its neighbour)
            kk = S[rep, j] * n + wv
            pos = np.searchsorted(ekeys, kk)
            pos[pos >= len(ekeys)] = len(ekeys) - 1
            hit = ekeys[pos] == kk
            ok &= hit
            nv = np.maximum(nv, np.where(hit, ew[eperm[pos]], 0.0))
        rep, wv, nv = rep[ok], wv[ok], nv[ok]
        T = np.c_[S[rep], wv]
        o = np.lexsort(tuple(T[:, j] for j in range(d + 1, -1, -1)) + (nv,))
        T, nv, rep, wv = T[o], nv[o], rep[o], wv[o]
        self.S.append(T)
        self.v.append(nv)
        k2 = rep * n + wv                 # (number of the face without the last vertex) * n + last vertex
        ko = np.argsort(k2, kind="stable")
        self._keys.append(k2[ko])
        self._kperm.append(ko.astype(np.int64))

    # ---- lookups
    def index(self, T):
        """numbers of the simplices with vertex tuples T (m, d+1), sorted rows; -1 where T is not a simplex"""
        T = np.asarray(T, dtype=np.int64)
        d = T.shape[1] - 1
        idx = T[:, 0].copy()
        good = np.ones(len(T), bool)
        for j in range(1, d + 1):
            kk = idx * self.n + T[:, j]
            ks = self._keys[j]
            if len(ks) == 0:
                return np.full(len(T), -1, np.int64)
            pos = np.searchsorted(ks, kk)
            pos[pos >= len(ks)] = len(ks) - 1
            good &= ks[pos] == kk
            idx = np.where(good, self._kperm[j][pos], 0)
        return np.where(good, idx, -1)

    def faces(self, N, drop):
        """for every N-simplex, the number of its face without the vertex positions in `drop` (a tuple)"""
        keep = [j for j in range(N + 1) if j not in drop]
        if not keep:
            raise ValueError("drop: at most N positions")
        return self.index(self.S[N][:, keep])

    def cofacets(self, d):
        """cof[i]: sorted numbers of the (d+1)-simplices containing d-simplex i (a CSR: ptr, idx)"""
        if d not in self._cof:
            Sd1 = self.S[d + 1]
            M = len(Sd1)
            if M == 0:
                self._cof[d] = (np.zeros(len(self.S[d]) + 1, np.int64), np.zeros(0, np.int64))
            else:
                F = np.concatenate([self.faces(d + 1, (j,)) for j in range(d + 2)])
                J = np.tile(np.arange(M, dtype=np.int64), d + 2)
                o = np.lexsort((J, F))
                F, J = F[o], J[o]
                self._cof[d] = (np.searchsorted(F, np.arange(len(self.S[d]) + 1)), J)
        return self._cof[d]

    def count(self, d):
        return len(self.S[d])

    def upto(self, d, t, side="right"):
        """number of d-simplices with value <= t (side 'right') or < t ('left')"""
        return int(np.searchsorted(self.v[d], t, side=side))


@dataclass
class BarK:
    dim: int
    birth: float
    death: float
    birth_simplex: int            # d-simplex number
    death_simplex: int            # (d+1)-simplex number; -1: essential
    cocycle: np.ndarray = field(default=None, repr=False)   # sorted d-simplex numbers of a representative


@dataclass
class Degree:
    bars: list                    # the pairs of this degree (Python path: zero-length ones too; C++ path: positive only)
    owner: object                 # (d+1)-simplex p -> d-simplex whose reduced column has pivot p (.get(p))
    reduced: object               # (d+1)-simplex p -> sorted reduced column (numbers of (d+1)-simplices)
    records: object = None        # d-simplex k (a column that was reduced) -> its record V_k (sorted d-simplices)


def _pop_pivot(heap):
    while heap:
        p = heapq.heappop(heap)
        if heap and heap[0] == p:
            heapq.heappop(heap)
            continue
        return p
    return None


def reduce_heap(vec, E, T, owner, R, extra=None, rec=None):
    """Reduce the cochain vec (row numbers; entries >= T ignored) by the coboundaries of a prefix: the reduced columns
    R[p] (pivot p, column owner.get(p) < E) restricted to rows < T, then by `extra` (pivot -> sorted list starting with
    the pivot).  Stops at the first pivot that neither eliminates (echelon form, as a column reduction).  Entries are
    kept in a heap with cancellation, so each step costs log(size) instead of a scan.  Returns (remainder as a sorted
    list, empty if vec is a coboundary plus extras; with rec: the set of edges x = sum of records used, so that
    delta x = the part removed by R)."""
    if isinstance(vec, np.ndarray):
        h = vec[vec < T].tolist()
        h.sort()
    else:
        h = sorted(int(v) for v in vec if v < T)
    x = set() if rec is not None else None
    push, pop = heapq.heappush, heapq.heappop
    while h:
        p = pop(h)
        if h and h[0] == p:
            pop(h)
            continue
        k = owner.get(p)
        if k is not None and k < E:
            r = R[p]
            t = int(np.searchsorted(r, T))
            for y in r[1:t].tolist():
                push(h, y)
            if rec is not None:
                rk = rec[k]
                x.symmetric_difference_update(rk[:int(np.searchsorted(rk, E))].tolist())
            continue
        ex = extra.get(p) if extra else None
        if ex is not None:
            for y in ex[1:]:
                push(h, y)
            continue
        h.append(p)
        vals, cnt = np.unique(np.asarray(h, dtype=np.int64), return_counts=True)
        return vals[cnt % 2 == 1].tolist(), x
    return [], x


def persistent_cohomology_k(F, upto):
    """degrees 0..upto of the FlagK F (upto < F.top: degree d needs the (d+1)-simplices).  Returns [Degree, ...]."""
    if upto >= F.top:
        raise ValueError("degree d needs the (d+1)-skeleton: upto < F.top")
    n = F.n
    eu, ev = F.S[1][:, 0], F.S[1][:, 1]
    ew = F.v[1]
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner0 = {}
    h0 = []
    for k, (a, b) in enumerate(zip(eu.tolist(), ev.tolist())):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            owner0[k] = -1
            h0.append(BarK(0, 0.0, float(ew[k]), -1, k))
    h0 += [BarK(0, 0.0, INF, v, -1) for v in range(n) if root(v) == v]
    out = [Degree(h0, owner0, {})]
    lib = _clib()
    for d in range(1, upto + 1):
        cleared = out[-1].owner
        if lib is not None:
            out.append(_reduce_c(lib, F, d, cleared))
            continue
        ptr, cidx = F.cofacets(d)
        vd, vd1 = F.v[d], F.v[d + 1]
        owner, R, V, bars = {}, {}, {}, []
        for k in range(F.count(d) - 1, -1, -1):
            if k in cleared:
                continue
            col = cidx[ptr[k]:ptr[k + 1]]
            if len(col) and int(col[0]) not in owner:
                p = int(col[0])
                owner[p] = k
                R[k] = col
                V[k] = np.array([k], dtype=np.int64)
                bars.append(BarK(d, float(vd[k]), float(vd1[p]), k, p, V[k]))
                continue
            heap = col.tolist()
            rs = {k}
            p = _pop_pivot(heap)
            while p is not None:
                o = owner.get(p)
                if o is None:
                    break
                for x in R[o][1:].tolist():
                    heapq.heappush(heap, x)
                rs.symmetric_difference_update(V[o].tolist())
                p = _pop_pivot(heap)
            rec = np.array(sorted(rs), dtype=np.int64)
            if p is not None:
                rest, cnt = np.unique(np.asarray(heap, dtype=np.int64), return_counts=True)
                R[k] = np.r_[np.int64(p), rest[cnt % 2 == 1]]
                owner[p] = k
                V[k] = rec
                bars.append(BarK(d, float(vd[k]), float(vd1[p]), k, p, rec))
            else:
                bars.append(BarK(d, float(vd[k]), INF, k, -1, rec))
        out.append(Degree(bars, owner, {p: R[k] for p, k in owner.items()}, V))
    return out


def _reduce_c(lib, F, d, cleared):
    """degree d by het/coch.cpp; the same pairs, reduced columns and records as the Python loop"""
    ptr, cidx = F.cofacets(d)
    ncols, nrows = F.count(d), F.count(d + 1)
    ptr = np.ascontiguousarray(ptr, np.int64)
    cidx = np.ascontiguousarray(cidx, np.int64)
    clr = np.zeros(ncols, np.uint8)
    if isinstance(cleared, _Owner):
        clr[np.flatnonzero(cleared.a[:ncols] >= 0)] = 1
    else:
        ks = np.fromiter((k for k in cleared if k < ncols), dtype=np.int64)
        clr[ks] = 1
    P = ctypes.POINTER(ctypes.c_longlong)
    h = lib.coch_reduce(ncols, nrows, ptr.ctypes.data_as(P), cidx.ctypes.data_as(P),
                        clr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    try:
        piv = np.empty(ncols, np.int64)
        Rptr, Vptr = np.empty(ncols + 1, np.int64), np.empty(ncols + 1, np.int64)
        Ridx = np.empty(lib.coch_nnz(h, 0), np.int64)
        Vidx = np.empty(lib.coch_nnz(h, 1), np.int64)
        lib.coch_fetch(h, piv.ctypes.data_as(P), Rptr.ctypes.data_as(P), Ridx.ctypes.data_as(P),
                       Vptr.ctypes.data_as(P), Vidx.ctypes.data_as(P))
    finally:
        lib.coch_free(h)
    own = np.full(nrows, -1, np.int64)
    pk = np.flatnonzero(piv >= 0)
    own[piv[pk]] = pk
    owner = _Owner(own)
    vd, vd1 = F.v[d], F.v[d + 1]
    death = np.full(ncols, INF)
    death[pk] = vd1[piv[pk]]
    live = np.flatnonzero((piv != -2) & (death > vd))
    bars = [BarK(d, float(vd[k]), float(death[k]), int(k), int(piv[k]) if piv[k] >= 0 else -1,
                 Vidx[Vptr[k]:Vptr[k + 1]]) for k in live[::-1].tolist()]
    return Degree(bars, owner, _CSR(Rptr, Ridx, owner), _CSR(Vptr, Vidx))
