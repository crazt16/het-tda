"""Flag (clique) filtration up to dimension 2 from a weighted edge list.

Vertices enter at 0, an edge at its weight, a triangle at its longest edge.  Simplex-wise order: by value, then
dimension, then (edges) the endpoints, (triangles) the position of the longest edge and the third vertex.  Every face
precedes its cofaces and all edges of a value precede the triangles of that value, so the subcomplex of the simplices
with value <= t is a prefix of the edge list and a prefix of the triangle list.

Only the 2-skeleton is needed for H^1 x H^1 -> H^2: the product of two cocycles is a cocycle, and whether a 2-cochain
is a coboundary depends on edges and triangles only.
"""
import numpy as np


class Flag2:
    """2-skeleton of a flag filtration.

    Edges k = 0..m-1 sorted by (value, u, v): eu[k] < ev[k], ew[k].
    Triangles j = 0..T-1 sorted by (value, last edge, third vertex): vertices p < q < r in tp, tq, tr,
    edges t_pq, t_qr, t_pr (edge indices), value tv[j].
    """

    def __init__(self, n, rows, cols, vals):
        r = np.asarray(rows, dtype=np.int64).ravel()
        c = np.asarray(cols, dtype=np.int64).ravel()
        w = np.asarray(vals, dtype=np.float64).ravel()
        if not (len(r) == len(c) == len(w)):
            raise ValueError("rows, cols, vals: one entry per edge")
        if len(r) and (min(r.min(), c.min()) < 0 or max(r.max(), c.max()) >= n or (r == c).any()):
            raise ValueError("edges: vertices in 0..n-1, no loops")
        if len(w) and (not np.isfinite(w).all() or w.min() < 0):
            raise ValueError("edge values: finite and >= 0")
        lo, hi = np.minimum(r, c), np.maximum(r, c)
        o = np.lexsort((hi, lo, w))
        lo, hi, w = lo[o], hi[o], w[o]
        if len(lo) > 1:
            key = lo * int(n) + hi
            if len(np.unique(key)) != len(key):
                raise ValueError("edges: every pair at most once")
        self.n = int(n)
        self.eu, self.ev, self.ew = lo, hi, w
        self.m = len(w)
        (self.tp, self.tq, self.tr, self.t_pq, self.t_qr, self.t_pr) = _triangles(self.n, lo, hi)
        self.tv = w[np.maximum(np.maximum(self.t_pq, self.t_qr), self.t_pr)] if len(self.tp) else np.zeros(0)
        self.T = len(self.tv)
        self._cob = None
        self._vcob = None

    def _reference_triangles(self):
        """the triangle list made one edge at a time (the definition; tests compare _triangles with it)"""
        lo, hi, w, m = self.eu, self.ev, self.ew, self.m
        nbr = [dict() for _ in range(self.n)]  # vertex -> {neighbour: edge index}, earlier edges only
        tp, tq, tr, epq, eqr, epr, tval = [], [], [], [], [], [], []
        for k in range(m):
            a, b = int(lo[k]), int(hi[k])
            Na, Nb = nbr[a], nbr[b]
            small, big = (Na, Nb) if len(Na) <= len(Nb) else (Nb, Na)
            common = sorted(x for x in small if x in big)
            wk = w[k]
            for x in common:
                if x < a:      # x < a < b
                    tp.append(x); tq.append(a); tr.append(b)
                    epq.append(Na[x]); eqr.append(k); epr.append(Nb[x])
                elif x < b:    # a < x < b
                    tp.append(a); tq.append(x); tr.append(b)
                    epq.append(Na[x]); eqr.append(Nb[x]); epr.append(k)
                else:          # a < b < x
                    tp.append(a); tq.append(b); tr.append(x)
                    epq.append(k); eqr.append(Nb[x]); epr.append(Na[x])
                tval.append(wk)
            Na[b] = k
            Nb[a] = k
        I = np.int64
        return (np.array(tp, I), np.array(tq, I), np.array(tr, I), np.array(epq, I), np.array(eqr, I),
                np.array(epr, I), np.array(tval, np.float64))

    # ---- coboundaries (sorted index arrays)
    def edge_cofacets(self):
        """cob[k]: sorted triangle indices containing edge k."""
        if self._cob is None:
            T = self.T
            E = np.concatenate([self.t_pq, self.t_qr, self.t_pr])
            J = np.tile(np.arange(T, dtype=np.int64), 3)
            o = np.lexsort((J, E))
            E, J = E[o], J[o]
            b = np.searchsorted(E, np.arange(self.m + 1))
            self._cob = [J[b[k]:b[k + 1]] for k in range(self.m)]
        return self._cob

    def vertex_cofacets(self):
        """vcob[v]: sorted edge indices at vertex v."""
        if self._vcob is None:
            V = np.concatenate([self.eu, self.ev])
            K = np.tile(np.arange(self.m, dtype=np.int64), 2)
            o = np.lexsort((K, V))
            V, K = V[o], K[o]
            b = np.searchsorted(V, np.arange(self.n + 1))
            self._vcob = [K[b[v]:b[v + 1]] for v in range(self.n)]
        return self._vcob

    # ---- prefixes
    def edges_upto(self, t):
        """number of edges with value <= t"""
        return int(np.searchsorted(self.ew, t, side="right"))

    def tris_upto(self, t):
        """number of triangles with value <= t"""
        return int(np.searchsorted(self.tv, t, side="right"))

    def edge_pairs(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        return np.c_[self.eu[idx], self.ev[idx]]


def _triangles(n, lo, hi):
    """All triangles p < q < r of the graph with edges k (lo[k] < hi[k], indexed in filtration order), in the order
    (last edge, third vertex): the order in which Flag2's definition makes them, vectorised per vertex.
    Returns tp, tq, tr, t_pq, t_qr, t_pr."""
    I = np.int64
    m = len(lo)
    empty = tuple(np.zeros(0, I) for _ in range(6))
    if m < 3:
        return empty
    key = lo * n + hi
    korder = np.argsort(key, kind="stable")
    skey = key[korder]
    o = np.lexsort((hi, lo))
    LO, HI, K = lo[o], hi[o], o.astype(I)
    starts = np.searchsorted(LO, np.arange(n + 1))
    parts = []
    for p in range(n):
        s, e = int(starts[p]), int(starts[p + 1])
        if e - s < 2:
            continue
        qs, ks = HI[s:e], K[s:e]
        iu, ju = np.triu_indices(e - s, 1)
        kk = qs[iu] * n + qs[ju]
        pos = np.searchsorted(skey, kk)
        pos[pos >= m] = m - 1
        ok = skey[pos] == kk
        if not ok.any():
            continue
        iu, ju = iu[ok], ju[ok]
        parts.append((np.full(len(iu), p, I), qs[iu], qs[ju], ks[iu], korder[pos[ok]].astype(I), ks[ju]))
    if not parts:
        return empty
    tp, tq, tr, epq, eqr, epr = (np.concatenate(c) for c in zip(*parts))
    last = np.maximum(np.maximum(epq, eqr), epr)
    third = np.where(last == epq, tr, np.where(last == eqr, tp, tq))
    s = np.lexsort((third, last))
    return tp[s], tq[s], tr[s], epq[s], eqr[s], epr[s]


def vr_edges(X=None, D=None, threshold=None):
    """Edges of the Vietoris-Rips filtration (diameter convention, as Ripser and HET) up to the threshold.
    Returns (n, rows, cols, vals, threshold); default threshold: the enclosing radius (no finite bar is lost)."""
    from scipy.spatial.distance import pdist, squareform
    if D is not None:
        D = np.asarray(D, dtype=np.float64)
        n = D.shape[0]
        iu = np.triu_indices(n, 1)
        w = D[iu]
        Dsq = D
    else:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        n = X.shape[0]
        w = pdist(X)
        iu = np.triu_indices(n, 1)
        Dsq = None
    if threshold is None:
        S = Dsq if Dsq is not None else squareform(w)
        threshold = float(np.min(np.max(S, axis=1)))
    keep = w <= threshold
    return n, iu[0][keep].astype(np.int64), iu[1][keep].astype(np.int64), w[keep], float(threshold)
