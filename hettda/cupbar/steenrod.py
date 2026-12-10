"""Persistent Steenrod squares  Sq^k : H^n -> H^(n+k)  over F2 (exact).

Cochain formula.  Sq^k(a) = a u_(n-k) a, with the cup-i products of Medina-Mardones (New formulas for cup-i products
and fast computation of Steenrod squares): on an N-simplex s = [v0 < ... < vN], N = n + k,

    Sq^k(a)(s) = sum over U subset of {0..N}, |U| = 2k, with |U0| = |U1| = k, of  a(s without U0) * a(s without U1),

where for U = {u1 < ... < u2k}:  U0 = {uj : uj = j mod 2},  U1 = {uj : uj != j mod 2}.  k = n gives the
Alexander-Whitney square a(v0..vn) a(vn..v2n); k = 1, n = 2 gives a(013) a(123) + a(023) a(012).  For a cocycle the
result is a cocycle, and its class does not depend on the representative (tests check both on random cochains).

Persistence.  Sq^k commutes with restriction, so I_t = im(Sq^k : H^n(K_t) -> H^N(K_t)) is a persistence submodule of
H^N.  The classes of the representative cocycles a_j of the H^n bars alive at t span H^n(K_t) and Sq^k is linear on
cohomology, so I_t = span{[Sq^k(a_j)|K_t]}.  The generator Sq^k(a_j) is a cocycle on every prefix before the death of
bar j; its barcode is found as for cup products (cupbar.cup): generators sorted by death (latest first), each one
independent of the earlier ones plus B^N exactly on an interval [b, death), found by binary search over the
N-simplices.  B^N of a prefix is spanned by the reduced columns of degree N-1 restricted to it (cupbar.flagk).
The bars [b, death) are the barcode of I (the 'Steenrod barcode' of Lupo, Medina-Mardones and Tauzin).
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .flagk import FlagK, persistent_cohomology_k


def sq_terms(n, k):
    """the pairs (U0, U1) of vertex positions to drop, for Sq^k on n-cochains"""
    N = n + k
    out = []
    for U in combinations(range(N + 1), 2 * k):
        U0 = tuple(u for j, u in enumerate(U, 1) if (u - j) % 2 == 0)
        U1 = tuple(u for j, u in enumerate(U, 1) if (u - j) % 2 == 1)
        if len(U0) == k and len(U1) == k:
            out.append((U0, U1))
    return out


class SqCochains:
    """Sq^k on n-cochains of a FlagK, many cochains at a time (64 per machine word)."""

    def __init__(self, F, n, k):
        self.F, self.n, self.k, self.N = F, n, k, n + k
        self.terms = sq_terms(n, k)
        drops = sorted({t for pair in self.terms for t in pair})
        self.face = {dr: F.faces(self.N, dr) for dr in drops}

    def __call__(self, cochains, chunk=256):
        """cochains: list of sorted arrays of n-simplex numbers -> list of sorted arrays of N-simplex numbers"""
        F, n, N = self.F, self.n, self.N
        ns, NN = F.count(n), F.count(N)
        out = [np.zeros(0, np.int64) for _ in cochains]
        if NN == 0 or not self.terms:
            return out
        for c0 in range(0, len(cochains), chunk):
            part = cochains[c0:c0 + chunk]
            W = (len(part) + 63) // 64
            bits = np.zeros((ns, W), np.uint64)
            for j, a in enumerate(part):
                bits[np.asarray(a, np.int64), j >> 6] |= np.uint64(1) << np.uint64(j & 63)
            acc = np.zeros((NN, W), np.uint64)
            for A, B in self.terms:
                acc ^= bits[self.face[A]] & bits[self.face[B]]
            for w in range(W):
                col = acc[:, w]
                rows = np.flatnonzero(col)
                if len(rows) == 0:
                    continue
                vals = col[rows]
                for b in range(min(64, len(part) - 64 * w)):
                    sel = ((vals >> np.uint64(b)) & np.uint64(1)).astype(bool)
                    if sel.any():
                        out[c0 + 64 * w + b] = rows[sel]
        return out


class ImageEngine:
    """Linear algebra on N-cochains of prefixes: B^N(K) from the reduced columns of degree N-1."""

    def __init__(self, F, deg, N):
        self.F, self.N = F, N
        self.owner, self.R = deg.owner, deg.reduced

    def prefix(self, q):
        """(E, T): numbers of (N-1)- and N-simplices of the prefix ending with N-simplex q"""
        F = self.F
        return F.upto(self.N - 1, F.v[self.N][q]), q + 1

    def reduce(self, vec, E, T, extra):
        owner, R = self.owner, self.R
        while vec:
            p = min(vec)
            k = owner.get(p)
            if k is not None and k < E:
                r = R[p]
                vec.symmetric_difference_update(r[:int(np.searchsorted(r, T))].tolist())
                continue
            x = extra.get(p)
            if x is None:
                return vec
            vec ^= x
        return vec

    @staticmethod
    def restrict(vec, T):
        return set(vec[:np.searchsorted(vec, T)].tolist())

    @staticmethod
    def first_true(lo, hi, pred):
        while lo < hi:
            mid = (lo + hi) // 2
            if pred(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo

    def image(self, gens):
        """gens: [(top, j, vec, lo)], vec = sorted N-simplex numbers, a cocycle on the prefixes q < top.
        Returns [(birth_q, j)] for the generators that carry a bar [value(birth_q), death_j)."""
        gens = sorted(gens, key=lambda g: -g[0])
        found = []
        for top, j, vec, lo in gens:
            if lo >= top:
                continue

            def indep(q, vec=vec):
                E, T = self.prefix(q)
                extra = {}
                for f in found:
                    if f[0] <= q:
                        y = self.reduce(self.restrict(f[2], T), E, T, extra)
                        if y:
                            extra[min(y)] = y
                return bool(self.reduce(self.restrict(vec, T), E, T, extra))
            if not indep(top - 1):
                continue
            b = self.first_true(lo, top - 1, indep)
            found.append((b, j, vec))
        return [(b, j) for b, j, _ in found]

    def single(self, gens):
        """for each generator alone: [(birth_q, j)] where its class is nonzero on [value(birth_q), death_j)"""
        out = []
        for top, j, vec, lo in gens:
            if lo >= top:
                continue

            def nonzero(q, vec=vec):
                E, T = self.prefix(q)
                return bool(self.reduce(self.restrict(vec, T), E, T, {}))
            if not nonzero(top - 1):
                continue
            out.append((self.first_true(lo, top - 1, nonzero), j))
        return out


@dataclass
class SteenrodResult:
    k: int
    n: int
    threshold: float
    hn: np.ndarray                         # (m, 2) the H^n bars used (positive length, longest first)
    sq: np.ndarray                         # (r, 2) barcode of im(Sq^k: H^n -> H^(n+k)), longest first
    sq_source: list                        # for each sq bar: index into hn of the generator that carries it
    single: list = None                    # dicts {i, birth, death}: [Sq^k(a_i)] != 0 on [birth, death)
    simplices: list = None                 # number of simplices of each dimension 0..n+k
    bars: list = field(default=None, repr=False)
    F: FlagK = field(default=None, repr=False)


def steenrod_persistence(edges=None, n_vertices=None, X=None, D=None, threshold=None, k=1, n=1,
                         min_persistence=0.0, single=True, budget=60_000_000):
    """Barcode of im(Sq^k: H^n -> H^(n+k)) of a flag (Vietoris-Rips) filtration over F2.

    edges=(rows, cols, vals) with n_vertices, or X (points) / D (distance matrix) with threshold (default: the
    enclosing radius).  min_persistence: only H^n bars longer than this generate (0: all, the exact image)."""
    if k < 1 or n < 1:
        raise ValueError("k >= 1, n >= 1")
    N = n + k
    if edges is not None:
        r, c, w = (np.asarray(a) for a in edges)
        nv = int(n_vertices) if n_vertices is not None else (int(max(r.max(), c.max())) + 1 if len(r) else 0)
        thr = float(w.max()) if threshold is None and len(w) else float(threshold or 0.0)
        keep = w <= thr
        r, c, w = r[keep], c[keep], w[keep]
    else:
        from .filtration import vr_edges
        nv, r, c, w, thr = vr_edges(X, D, threshold)
    F = FlagK(nv, r, c, w, top=N, budget=budget)
    empty = SteenrodResult(k, n, thr, np.zeros((0, 2)), np.zeros((0, 2)), [], [] if single else None,
                           [F.count(d) for d in range(N + 1)], [], F)
    if k > n:          # Sq^k vanishes on H^n for k > n
        return empty
    degs = persistent_cohomology_k(F, upto=N - 1)
    bars = [b for b in degs[n].bars if b.death > b.birth]
    bars.sort(key=lambda b: (-(b.death - b.birth), b.birth))
    hn = np.array([(b.birth, b.death) for b in bars], float).reshape(-1, 2)
    used = [i for i, b in enumerate(bars) if b.death - b.birth > min_persistence]
    sq = SqCochains(F, n, k)([bars[i].cocycle for i in used])
    vN = F.v[N]
    NN = len(vN)
    gens = []
    for i, vec in zip(used, sq):
        b = bars[i]
        if len(vec) == 0:
            continue
        if b.death_simplex < 0:
            top = NN
        elif n + 1 == N:
            top = int(b.death_simplex)
        else:
            top = int(np.searchsorted(vN, b.death, side="left"))
        lo = max(int(np.searchsorted(vN, b.birth, side="left")), int(vec[0]))
        gens.append((top, i, vec, lo))
    eng = ImageEngine(F, degs[N - 1], N)
    out = []
    for q, i in eng.image(gens):
        bv, dv = float(vN[q]), bars[i].death
        if dv > bv:
            out.append((bv, dv, i))
    out.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    sg = None
    if single:
        sg = []
        for q, i in eng.single(gens):
            bv, dv = float(vN[q]), bars[i].death
            if dv > bv:
                sg.append({"i": i, "birth": bv, "death": dv})
        sg.sort(key=lambda x: (-(x["death"] - x["birth"]), x["i"]))
    return SteenrodResult(k, n, thr, hn, np.array([(a, b) for a, b, _ in out], float).reshape(-1, 2),
                          [i for _, _, i in out], sg, [F.count(d) for d in range(N + 1)], bars, F)
