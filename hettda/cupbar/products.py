"""Cup products in every degree, k-fold products and the persistent cup-length (F2, exact).

Modules.  H^p (p >= 1) with the representative cocycles of cupbar.flagk.  I^1 = H^+, and for k >= 2
    I^k_N = image of the cup product  H^p x I^(k-1)_(N-p) -> H^N,  summed over p >= 1,
the span of the k-fold products of positive-degree classes in degree N.  Restriction is a ring map, so every I^k_N
is a persistence submodule of H^N; over F2 the ring is commutative, so multiplying I^(k-1) by H^+ on one side
gives every k-fold product.  At a value t the classes of the H^p bars alive at t span H^p(K_t) and the generators of
the I^(k-1) bars alive at t span I^(k-1)(K_t) (elder rule, as in cupbar.cup), so the products of those cochains
(Alexander-Whitney: (a u b)(v0..vN) = a(v0..vp) b(vp..vN)) span I^k_N(K_t).

Barcode of I^k_N: the elder rule of cupbar.fast with the H^N barcode as the guide.  I^k_N is a submodule of H^N, so
(induced matching) each of its bars [b, d) has an H^N bar [b, d2) with d2 >= d; a product generator with
lo = max(births) and top = min(deaths) can start only at such a b with lo <= b < top <= d2.

Persistent cup-length (Contessoto, Memoli, Stefanou, Zhou).  cl(a, b), a <= b, is the cup-length of the image ring
im(H^*(K_b) -> H^*(K_a)).  A k-fold product x1...xk of classes at b restricts to the k-fold product of the
restrictions, so cl(a, b) >= k iff some element of I^k at b stays nonzero at a, i.e. iff some bar of I^k (any degree)
contains [a, b]:  cl(a, b) = max{k : a bar [s, e) of I^k with s <= a and b < e}.
"""
from dataclasses import dataclass, field

import numpy as np

from .flagk import FlagK, persistent_cohomology_k, reduce_heap


@dataclass
class Gen:
    deg: int
    birth: float
    death: float
    vec: np.ndarray = field(repr=False)     # sorted deg-simplex numbers: a cocycle on every prefix before `death`
    src: tuple = ()                         # ('H', p, i) or ('x', factor gen, other gen)


class ProductEngine:
    def __init__(self, F, degs):
        self.F, self.degs = F, degs
        self._inv = {}

    def _face_inverse(self, N, keep_front, p):
        """CSR over p-simplices: the N-simplices whose front (keep_front) or back p-face is that simplex"""
        key = (N, keep_front, p)
        if key not in self._inv:
            drop = tuple(range(p + 1, N + 1)) if keep_front else tuple(range(0, N - p))
            f = self.F.faces(N, drop)
            o = np.argsort(f, kind="stable")
            ptr = np.searchsorted(f[o], np.arange(self.F.count(p) + 1))
            self._inv[key] = (ptr, o.astype(np.int64))
        return self._inv[key]

    def _incidence(self, gens, N, front):
        """sparse (N-simplices x gens): gen(front or back face of the N-simplex)"""
        from scipy.sparse import csc_matrix
        p = gens[0].deg
        ptr, idx = self._face_inverse(N, front, p)
        cols, rows = [], []
        for j, g in enumerate(gens):
            v = np.asarray(g.vec, np.int64)
            if not len(v):
                continue
            ln = ptr[v + 1] - ptr[v]
            st = ptr[v]
            tot = int(ln.sum())
            if not tot:
                continue
            r = idx[np.repeat(st - np.concatenate(([0], np.cumsum(ln)[:-1])), ln) + np.arange(tot)]
            rows.append(r)
            cols.append(np.full(tot, j, np.int64))
        NN = self.F.count(N)
        if not rows:
            return csc_matrix((NN, len(gens)), dtype=np.int32)
        r, c = np.concatenate(rows), np.concatenate(cols)
        return csc_matrix((np.ones(len(r), np.int32), (r, c)), shape=(NN, len(gens)))

    def products(self, A, B, N, target, symmetric=False):
        """candidate generators a u b (a in A, deg p; b in B, deg N - p) guided by the H^N barcode `target`.
        Returns [(top, lo, vec, starts, (a, b))] with nonzero product cochains."""
        if not A or not B or self.F.count(N) == 0:
            return []
        t = np.asarray(target, float).reshape(-1, 2)
        t = t[t[:, 1] > t[:, 0]]
        if not len(t):
            return []
        ab, ad = np.array([g.birth for g in A]), np.array([g.death for g in A])
        bb, bd = np.array([g.birth for g in B]), np.array([g.death for g in B])
        sv = np.unique(t[:, 0])
        nB = len(B)
        keys = []
        for b2, d2 in t:
            IA = np.flatnonzero((ab <= b2) & (ad > b2))
            IB = np.flatnonzero((bb <= b2) & (bd > b2))
            if not len(IA) or not len(IB):
                continue
            I, J = np.meshgrid(IA, IB, indexing="ij")
            I, J = I.ravel(), J.ravel()
            ok = np.minimum(ad[I], bd[J]) <= d2
            if symmetric:
                ok &= I <= J
            if ok.any():
                keys.append((I[ok] * nB + J[ok]) * len(sv) + int(np.searchsorted(sv, b2)))
        if not keys:
            return []
        K = np.unique(np.concatenate(keys))
        pair, start = K // len(sv), K % len(sv)
        first = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1]
        off = np.r_[first, len(K)]
        up = pair[first]
        PI, PJ = up // nB, up % nB
        A1 = self._incidence(A, N, True)          # a on the front p-face
        B2 = self._incidence(B, N, False)         # b on the back (N - p)-face
        C = (A1.T @ B2).tocsr()
        nz = np.asarray(C[PI, PJ]).ravel() > 0
        out = []
        for q in np.flatnonzero(nz):
            i, j = int(PI[q]), int(PJ[q])
            ti = A1.indices[A1.indptr[i]:A1.indptr[i + 1]]
            tj = B2.indices[B2.indptr[j]:B2.indptr[j + 1]]
            vec = np.intersect1d(ti, tj)
            if not len(vec):
                continue
            top = min(A[i].death, B[j].death)
            lo = max(A[i].birth, B[j].birth)
            out.append((top, lo, vec, sv[start[off[q]:off[q + 1]]], (i, j)))
        return out

    # ---- elder rule (values) in degree N
    def _reduce(self, N, vec, E, T, extra):
        deg = self.degs[N - 1]
        return reduce_heap(vec, E, T, deg.owner, deg.reduced, extra)[0]

    def image(self, N, gens):
        """elder rule over candidate generators (top, lo, vec, starts, src): [(birth, top, vec, src)]"""
        F = self.F
        found = []

        def prefix(v):
            return F.upto(N - 1, v), F.upto(N, v)

        for top, lo, vec, starts, src in sorted(gens, key=lambda g: -g[0]):
            def indep(v, vec=vec):
                E, T = prefix(v)
                extra = {}
                for f in found:
                    if f[0] <= v:
                        y = self._reduce(N, f[2], E, T, extra)
                        if y:
                            extra[y[0]] = y
                return bool(self._reduce(N, vec, E, T, extra))
            if not indep(starts[-1]):
                continue
            lo_i, hi_i = 0, len(starts) - 1
            while lo_i < hi_i:
                mid = (lo_i + hi_i) // 2
                if indep(starts[mid]):
                    hi_i = mid
                else:
                    lo_i = mid + 1
            found.append((float(starts[lo_i]), top, vec, src))
        return found


@dataclass
class CupLengthResult:
    maxdeg: int
    threshold: float
    images: dict                       # images[k][N]: (m, 2) barcode of I^k in degree N (k = 1: H^N from the guide)
    gens: dict = field(default=None, repr=False)   # gens[k][N]: [Gen] carrying the bars (k >= 2), and H^p for k = 1
    simplices: list = None

    def bars(self, k):
        """all bars of I^k (every degree), (m, 3): degree, birth, death"""
        rows = [(N, b, d) for N, B in self.images.get(k, {}).items() for b, d in B]
        return np.array(rows, float).reshape(-1, 3)

    def cup_length(self, a, b=None):
        """cl(a, b) = cup-length of im(H*(K_b) -> H*(K_a)), a <= b (b = a: the cup-length of H*(K_a))"""
        b = a if b is None else b
        cl = 0
        for k in sorted(self.images):
            B = self.bars(k)
            if len(B) and ((B[:, 1] <= a) & (B[:, 2] > b)).any():
                cl = k
        return cl

    def max_cup_length(self):
        return max([k for k in self.images if len(self.bars(k))], default=0)


def cup_length_persistence(edges, n_vertices, maxdeg=3, kmax=None, threshold=None, min_persistence=0.0,
                           guide=None, budget=60_000_000):
    """k-fold cup products in degrees <= maxdeg and the persistent cup-length of a flag filtration (F2).

    edges=(rows, cols, vals); guide: {N: (m, 2)} the H^N barcodes for N = 1..maxdeg of the same filtration (computed
    with HET when None).  min_persistence: only H^p bars longer than this enter as factors (0: all, exact).
    kmax: the largest k (default maxdeg)."""
    r, c, w = (np.asarray(a) for a in edges)
    nv = int(n_vertices)
    thr = float(w.max()) if threshold is None and len(w) else float(threshold or 0.0)
    keep = w <= thr
    r, c, w = r[keep], c[keep], w[keep]
    D = int(maxdeg)
    if D < 2:
        raise ValueError("maxdeg >= 2")
    kmax = D if kmax is None else min(int(kmax), D)
    if guide is None:
        from .het_bridge import load_hetpy
        load_hetpy()
        import hetph
        lo, hi = np.minimum(r, c).astype(np.int32), np.maximum(r, c).astype(np.int32)
        dg = hetph.flag_persistence(nv, lo, hi, np.asarray(w, float), maxdim=D)
        guide = {N: np.asarray(dg[N], float).reshape(-1, 2) for N in range(1, D + 1)}
    F = FlagK(nv, r, c, w, top=D, budget=budget)
    degs = persistent_cohomology_k(F, upto=D - 1)
    eng = ProductEngine(F, degs)
    H = {}
    for p in range(1, D):
        bars = [b for b in degs[p].bars if b.death - b.birth > min_persistence]
        bars.sort(key=lambda b: (-(b.death - b.birth), b.birth))
        H[p] = [Gen(p, b.birth, b.death, b.cocycle, ("H", p, i)) for i, b in enumerate(bars)]
    images = {1: {N: np.asarray(guide[N], float)[np.asarray(guide[N])[:, 1] > np.asarray(guide[N])[:, 0]]
                  for N in range(1, D + 1)}}
    gens = {1: H}
    for k in range(2, kmax + 1):
        images[k], gens[k] = {}, {}
        for N in range(k, D + 1):
            cand = []
            for p in range(1, N):
                q = N - p
                if k == 2:
                    if p > q:
                        continue
                    fam = H.get(q, [])
                else:
                    fam = gens[k - 1].get(q, [])
                cand += eng.products(H.get(p, []), fam, N, guide[N], symmetric=(k == 2 and p == q))
            found = eng.image(N, cand)
            images[k][N] = np.array([(b, d) for b, d, _, _ in found], float).reshape(-1, 2)
            gens[k][N] = [Gen(N, b, d, v, ("x",) + tuple(s)) for b, d, v, s in found]
        if not any(len(x) for x in images[k].values()):
            break
    return CupLengthResult(D, thr, images, gens, [F.count(d) for d in range(D + 1)])
