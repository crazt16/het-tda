"""Coefficient-independent certificates on a weighted flag filtration, before enumeration.

Vertex set is fixed, all vertex times are 0. An omitted edge never appears.
No floating-point spectral decisions in this module. The matrix size limit affects
only the optional search. Explicit anchor sets can be certified without an n x n table.
"""

from dataclasses import dataclass, field
from math import inf, isfinite
import numpy as np


def edge_arrays(graph):
    """Validate and order an edge table. Accept already-columnar input too."""
    n, e = graph
    if not isinstance(n, (int, np.integer)) or not 0 <= n < 2**21:
        raise ValueError("need 0 <= n < 2^21")
    n = int(n)
    if isinstance(e, dict):
        u, v, w = (np.asarray(e[k]) for k in ("u", "v", "w"))
        if any(a.ndim != 1 or len(a) != len(u) for a in (u, v, w)):
            raise ValueError("edge arrays of unequal size")
    else:
        if not isinstance(e, (np.ndarray, tuple, list)):
            e = list(e)
        if len(e) == 0:
            return n, np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float64)
        a = np.asarray(e, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError("expected one triple (u,v,w) per row")
        u, v, w = a.T
    w = np.ascontiguousarray(w, np.float64)
    if len(u) >= 2**31 or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("need fewer than 2^31 finite nonnegative edge weights")
    if any(
        a.dtype.kind not in "iuf"
        or (a < 0).any()
        or (a >= n).any()
        or (a.dtype.kind == "f" and not (a == np.floor(a)).all())
        for a in (u, v)
    ):
        raise ValueError("invalid vertex index")
    u, v = np.ascontiguousarray(u, np.int32), np.ascontiguousarray(v, np.int32)
    if (u == v).any():
        raise ValueError("self-loop")
    if (u > v).any():
        u, v = np.minimum(u, v), np.maximum(u, v)
    # Endpoints < 2^21, so this encoding is injective and safe in int64.
    key = u.astype(np.int64) * n + v
    if len(key) > 1 and not (key[1:] > key[:-1]).all():
        idx = np.argsort(key, kind="stable")
        key = key[idx]
        if (key[1:] == key[:-1]).any():
            raise ValueError("duplicate undirected edge")
        u, v, w = u[idx], v[idx], w[idx]
    return n, u, v, w


def check_degree(k):
    if type(k) is not int or k < 1:
        raise ValueError("use a positive integer degree")


@dataclass(frozen=True)
class Cut:
    radius: float
    method: str
    k: int
    n: int
    detail: dict = field(default_factory=dict)
    # If True, first radius for the named sufficient condition, not necessarily
    # the earliest scale of permanent homology vanishing.
    earliest: bool = False

    @property
    def found(self):
        return isfinite(self.radius)

    @property
    def scope(self):
        return "characteristic-zero" if self.method in ("abm", "lew") else "all"


def no_cut(n, k, reason, **extra):
    return Cut(inf, "none", k, n, dict(reason=reason, **extra))


def _make_distance_table(n, u, v, w):
    d = np.full((n, n), np.inf)
    d[u, v] = d[v, u] = w
    np.fill_diagonal(d, 0.0)
    return d


class Graph:
    """Validated edge table. Use from_distances or from_points for Rips data."""

    def __init__(self, graph):
        n, u, v, w = edge_arrays(graph)
        self.n = n
        self._d = self._times = self._cone = None
        # Own our buffers so the source arrays cannot change a computed witness.
        self.u, self.v, self.w = (x.copy() for x in (u, v, w))
        for a in (self.u, self.v, self.w):
            a.flags.writeable = False

    @classmethod
    def from_distances(cls, D):
        D = np.asarray(D, dtype=float)
        if (
            D.ndim != 2
            or D.shape[0] != D.shape[1]
            or np.any(D < 0)
            or np.any(np.diag(D) != 0)
            or not np.array_equal(D, D.T)
        ):
            raise ValueError("expected symmetric nonnegative weights, zero diagonal, +inf allowed")
        n = len(D)
        i, j = np.triu_indices(n, 1)
        w = D[i, j]
        keep = np.isfinite(w)
        graph = cls((n, dict(u=i[keep], v=j[keep], w=w[keep])))
        graph._d = D.copy()
        graph._d.flags.writeable = False
        return graph

    @classmethod
    def from_points(cls, X):
        from scipy.spatial.distance import pdist, squareform

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("expected a finite point cloud")
        if not len(X):
            return cls((0, []))
        w = pdist(X)
        if not np.isfinite(w).all():
            raise ValueError("distance overflow")
        return cls.from_distances(squareform(w))

    def table(self):
        if self._d is None:
            self._d = _make_distance_table(self.n, self.u, self.v, self.w)
            self._d.flags.writeable = False
        return self._d

    def times(self):
        if self._times is None:
            self._times = np.unique(np.append(self.w, 0.0))
            self._times.flags.writeable = False
        return self._times

    def complement(self, r):
        if not isfinite(r) or r < 0:
            raise ValueError("need finite r >= 0")
        return self.table() > r

    def prefix(self, r=inf):
        if r == inf:
            return self.n, dict(u=self.u, v=self.v, w=self.w)
        mask = self.w < r  # Do not split equal-time simplices.
        return self.n, dict(u=self.u[mask], v=self.v[mask], w=self.w[mask])

    def cone(self, k):
        check_degree(k)
        if self.n < 2:
            return Cut(0.0, "trivial", k, self.n, {}, True)
        if self._cone is None:
            n = self.n
            d = np.bincount(self.u, minlength=n) + np.bincount(self.v, minlength=n)
            v = np.flatnonzero(d == n - 1)
            if len(v):
                rad = np.zeros(n)
                np.maximum.at(rad, self.u, self.w)
                np.maximum.at(rad, self.v, self.w)
                x = int(v[np.argmin(rad[v])])
                self._cone = (float(rad[x]), x)
            else:
                self._cone = (inf, None)
        r, x = self._cone
        if x is None:
            return no_cut(self.n, k, "no universal vertex")
        return Cut(r, "cone", k, self.n, dict(anchors=[x], miss=0), True)

    def _anchor_distances(self, A):
        n = self.n
        if self._d is not None:
            return self._d[:, A]
        if n * len(A) > 50_000_000:
            raise MemoryError("explicit anchors exceed 50 million distance entries")
        # Only retain columns incident to the selected anchors.
        out = np.full((n, len(A)), inf)
        rank = np.full(n, -1, dtype=np.int32)
        rank[A] = np.arange(len(A))
        out[A, rank[A]] = 0.0
        for lo in range(0, len(self.w), 262144):
            s = slice(lo, lo + 262144)
            for src, dst in ((self.u, self.v), (self.v, self.u)):
                idx = rank[src[s]]
                keep = idx >= 0
                out[dst[s][keep], idx[keep]] = self.w[s][keep]
        return out

    def anchors(self, k, A):
        """Earliest radius for this fixed clique and uniform missing-count bound."""
        check_degree(k)
        A = list(A)
        if (
            not A
            or not all(isinstance(v, (int, np.integer)) and 0 <= v < self.n for v in A)
            or len(A) != len(set(A))
        ):
            raise ValueError("expected distinct anchor indices")
        A = [int(v) for v in A]
        a = len(A)
        b = (a - 1) // (k + 1)
        D = self._anchor_distances(A)
        diam = float(np.max(D[A, :]))
        if not isfinite(diam):
            return no_cut(self.n, k, "anchor clique incomplete")
        target = a - b - 1
        R = float(np.max(np.partition(D, target, axis=1)[:, target]))
        t = max(R, diam)
        if not isfinite(t):
            return no_cut(self.n, k, "some vertices miss too many anchors")
        return Cut(t, "stars", k, self.n, dict(anchors=A, miss=b, diameter=diam, cover_radius=R), True)

    def _large(self, k):
        # Memory-safe fallback: try low-eccentricity candidates using small column sets.
        out = self.cone(k)
        if self.n < k + 2:
            return out
        deg = np.bincount(self.u, minlength=self.n) + np.bincount(self.v, minlength=self.n)
        if np.max(deg, initial=0) <= self.n - 1 - self.n / (k + 1):
            return out
        a = k + 2
        if self.n * a > 12_000_000:
            return out
        order = np.argsort(-deg, kind="stable")
        c = self.anchors(k, order[:a])
        if c.radius < out.radius:
            return c
        return out

    def universal(self, k, *, dense_limit=2048, effort=4):
        """Find a sufficient cutoff for Z and any field. Greedy search is conservative."""
        check_degree(k)
        if not isinstance(effort, int) or effort < 1 or dense_limit < 0:
            raise ValueError("invalid effort or dense size limit")
        if self.n < 2:
            return self.cone(k)
        if self.n > dense_limit:
            return self._large(k)
        best = self.cone(k)
        if self.n < k + 2 or best.radius == 0:
            return best
        times = self.times()
        hi = int(np.searchsorted(times, best.radius))
        lo = 0
        # A valid certificate at one scale remains valid for all later scales.
        # A failed greedy search is inconclusive. It can delay the cut, never advance it.
        while lo < hi:
            i = (lo + hi) // 2
            t = float(times[i])
            ans = universal_at(self.complement(t), k, effort)
            if ans:
                method, detail = ans
                best = Cut(t, method, k, self.n, detail)
                hi = i
            else:
                lo = i + 1
        # For a fixed successful anchor set, obtain the exact earliest radius.
        if best.method == "stars":
            fixed = self.anchors(k, best.detail["anchors"])
            if fixed.radius > best.radius:
                raise ArithmeticError("inconsistent star certificate")
            best = Cut(fixed.radius, "stars", k, self.n, fixed.detail)
        return best


def as_graph(graph):
    return graph if isinstance(graph, Graph) else Graph(graph)


def _first_anchors(H, d, m, effort):
    """Pack disjoint closed neighborhoods in the complement, then try larger cliques."""
    n = len(d)
    if n < m + 1 or int(np.min(d)) * m >= n:
        return
    order = np.argsort(d, kind="stable").tolist()
    B = np.packbits(H, axis=1, bitorder="little")
    neighbors = [int.from_bytes(row.tobytes(), "little") for row in B]
    closed = [x | (1 << i) for i, x in enumerate(neighbors)]
    for j in range(min(n, effort)):
        # Distinct seeds improve difficult near-ties without any randomness.
        seed = order[j]
        occ = closed[seed]
        A = [seed]
        for i in order:
            if not (occ & closed[i]):
                A.append(i)
                occ |= closed[i]
                if len(A) == m + 1:
                    return A
        if n < 2 * m + 1:
            continue
        # An independent set in the complement is a clique in the actual graph.
        A = [seed]
        forbidden = closed[seed]
        misses = H[seed].astype(np.int32)
        for i in order:
            if (forbidden >> i) & 1:
                continue
            forbidden |= closed[i]
            A.append(i)
            misses += H[i]
            if (len(A) - 1) % m == 0 and int(misses.max()) * m < len(A):
                return A
            if len(A) >= 8 * m + 1:
                break

    # Greedy seeds may all pick the same low-degree vertices. Such a vertex
    # can block two later anchors (e.g. a suspension pair). Try exchanging
    # several seeds. The node budget limits only the search for a witness.
    if m > 32:
        return
    sizes = (d + 1).tolist()
    remaining = 64 * effort

    def pack(avail, need, space):
        nonlocal remaining
        if len(avail) < need or not remaining:
            return
        if sum(sizes[x] for x in avail[:need]) > space:
            return
        if need == 1:
            return [avail[0]]
        for j, x in enumerate(avail):
            if not remaining or len(avail) - j < need or sizes[x] * need > space:
                break
            remaining -= 1
            sub = [y for y in avail[j + 1 :] if not closed[x] & closed[y]]
            found = pack(sub, need - 1, space - sizes[x])
            if found:
                return [x] + found

    return pack(order, m + 1, n)


def universal_at(H, k, effort=4):
    """H is a boolean adjacency matrix of the unweighted complement at a single time."""
    n = len(H)
    if n <= 1:
        return "trivial", {}
    d = H.sum(axis=1, dtype=np.int64)
    m = k + 1
    if not d.min():
        return "cone", dict(anchors=[int(d.argmin())], miss=0)
    q = min(len(d), 2 * m)
    upper = int(np.partition(d, len(d) - q)[-q:].sum())
    if upper < n:
        # No 2m vertices can totally dominate H, so no m edges can do so either.
        return "degree", dict(terms=q, degree_sum=upper)
    A = _first_anchors(H, d, m, effort)
    if A is not None:
        b = int(H[:, A].sum(axis=1).max())
        if b * m >= len(A) or H[np.ix_(A, A)].any():
            raise ArithmeticError("invalid anchor witness")
        return "stars", dict(anchors=A, miss=b)
    return None


def verify_universal(graph, cut):
    """Check a saved universal certificate directly, independent of greedy search."""
    g = as_graph(graph)
    if g.n != cut.n or cut.k < 1 or not cut.found or cut.radius < 0:
        return False
    if cut.method == "trivial":
        return g.n <= 1
    if cut.method in ("radial", "dismantle"):
        from .peel import verify_sequence

        return verify_sequence(g, cut.radius, cut.detail.get("removed", ()), cut.detail.get("into", ()))
    if cut.method in ("stars", "cone"):
        A = cut.detail.get("anchors", ())
        try:
            witness = g.anchors(cut.k, A)
        except (ValueError, TypeError):
            return False
        return witness.radius <= cut.radius
    if cut.method == "degree":
        seen = g.w <= cut.radius
        d = (g.n - 1) - np.bincount(g.u[seen], minlength=g.n) - np.bincount(g.v[seen], minlength=g.n)
        return int(np.sort(d)[::-1][: 2 * (cut.k + 1)].sum()) < g.n
    return False
