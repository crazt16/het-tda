"""Persistent cup products H^1 x H^1 -> H^2 over F2 (reference implementation, exact).

Setting.  K_g: the prefix of the simplex-wise filtration ending with triangle g (all edges of value <= w(g) and the
triangles 0..g).  H^* is contravariant: restriction H^*(K_g') -> H^*(K_g) for g <= g', and restriction is a ring map.

Generators.  For H^1 bars a, b with representative cocycles alpha, beta (cupbar.cohomology), the product
gamma = alpha u beta (Alexander-Whitney: gamma(pqr) = alpha(pq) beta(qr), p < q < r) is a cocycle on every K_g
before top = min(death(a), death(b)).  Classes alive at g span H^1(K_g), so
    I_g = image of  u : H^1(K_g) x H^1(K_g) -> H^2(K_g)  =  span{ [gamma|g] : generators with top > g }.
Over F2, [alpha u beta] = [beta u alpha], so the pairs a <= b suffice (squares a = b included).

Triviality.  [gamma|g] = 0 iff gamma|g lies in B^2(K_g) = delta C^1(K_g).  The reduced coboundary columns R_k of the
cohomology reduction (pivot = earliest triangle) restricted to K_g, for the edges k of K_g, are a basis of B^2(K_g)
in echelon form (their records V_k = {k} + later edges are unitriangular on the edges of K_g, and
(delta V_k)|K_g = delta(V_k|K_g)).  So one reduction serves every prefix.

Barcode of I (elder rule).  Sort the generators by top, latest first.  Dependence of a generator on the earlier
ones plus B^2 is inherited by restriction, so generator k is independent exactly on an interval [b_k, top_k); found by
binary search over the triangles.  The rank of I_t -> I_s is #{k : top_k > t, b_k <= s}, i.e. the bars [b_k, top_k)
are the barcode of I.  At a prefix only the earlier generators alive there matter (the others are dependent there).
Births happen only when triangles enter (an edge adds no triangle, so B^2 does not change), deaths only at the
deaths of H^1 bars.
"""
from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from .cohomology import INF, persistent_cohomology
from .filtration import Flag2, vr_edges


class CupEngine:
    def __init__(self, F, coh):
        self.F = F
        self.owner = coh.pivots      # triangle p -> edge k whose reduced column has pivot p
        self.R = coh.reduced         # triangle p -> sorted reduced column

    # ---- linear algebra on 2-cochains (Python sets of triangle indices)
    def prefix(self, j):
        """(E, T): numbers of edges and triangles of K_j (the prefix ending with triangle j)."""
        F = self.F
        return int(np.searchsorted(F.ew, F.tv[j], side="right")), j + 1

    def reduce(self, vec, E, T, extra):
        """Reduce the 2-cochain vec (a set of triangle indices < T) by B^2(K) + span(extra), K = (E edges, T triangles).
        extra: pivot -> set, an echelon basis (pivots disjoint from those of B^2(K)).  Returns the remainder."""
        owner, R = self.owner, self.R
        while vec:
            p = min(vec)
            k = owner.get(p)
            if k is not None and k < E:
                r = R[p]
                if isinstance(r, np.ndarray):
                    vec.symmetric_difference_update(r[:int(np.searchsorted(r, T))].tolist())
                else:
                    vec.symmetric_difference_update(r[:bisect_left(r, T)])
                continue
            x = extra.get(p)
            if x is None:
                return vec
            vec ^= x
        return vec

    def mask(self, bar):
        mk = np.zeros(self.F.m, dtype=bool)
        mk[bar.cocycle] = True
        return mk

    def product(self, a_mask, b_mask):
        """sorted triangle indices of alpha u beta (Alexander-Whitney, vertices in increasing order)"""
        F = self.F
        return np.flatnonzero(a_mask[F.t_pq] & b_mask[F.t_qr])

    @staticmethod
    def _restrict(vec, T):
        return set(vec[:np.searchsorted(vec, T)].tolist())

    def _generators(self, bars, masks):
        F = self.F
        tops = [b.death_simplex if b.death_simplex >= 0 else F.T for b in bars]
        gens = []
        for i in range(len(bars)):
            for j in range(i, len(bars)):
                top = min(tops[i], tops[j])
                lo = int(np.searchsorted(F.tv, max(bars[i].birth, bars[j].birth), side="left"))
                if lo >= top:
                    continue
                vec = self.product(masks[i], masks[j])
                if len(vec) == 0:
                    continue
                lo = max(lo, int(vec[0]))      # the product vanishes on the prefixes before its first triangle
                if lo >= top:
                    continue
                gens.append((top, i, j, vec, lo))
        return gens

    def _first_true(self, lo, hi, pred):
        """smallest j in [lo, hi] with pred(j), given pred monotone and pred(hi) true"""
        while lo < hi:
            mid = (lo + hi) // 2
            if pred(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo

    # ---- the image module (cup module) and the products one by one
    def image_bars(self, bars, masks):
        """Barcode of the image of H^1 x H^1 -> H^2 generated by `bars`.  Returns dicts
        {birth_tri, top, i, j}: the refined bar [birth_tri, top) (top = F.T: essential)."""
        gens = self._generators(bars, masks)
        gens.sort(key=lambda g: -g[0])   # latest top first
        found = []
        for top, i, j, vec, lo in gens:
            def indep(jj, vec=vec):
                E, T = self.prefix(jj)
                extra = {}
                for f in found:
                    if f["birth_tri"] <= jj:   # alive at jj (its top >= this top > jj)
                        y = self.reduce(self._restrict(f["vec"], T), E, T, extra)
                        if y:
                            extra[min(y)] = y
                return bool(self.reduce(self._restrict(vec, T), E, T, extra))
            if not indep(top - 1):
                continue
            b = self._first_true(lo, top - 1, indep)
            found.append({"birth_tri": b, "top": top, "i": i, "j": j, "vec": vec})
        return found

    def pair_bars(self, bars, masks):
        """For every pair a <= b: the interval on which [alpha_a u alpha_b] != 0 on its own."""
        out = []
        for top, i, j, vec, lo in self._generators(bars, masks):
            def nonzero(jj, vec=vec):
                E, T = self.prefix(jj)
                return bool(self.reduce(self._restrict(vec, T), E, T, {}))
            if not nonzero(top - 1):
                continue
            b = self._first_true(lo, top - 1, nonzero)
            out.append({"birth_tri": b, "top": top, "i": i, "j": j})
        return out

    def table(self, bars, masks, t):
        """At scale t: rank of the cup image in H^2 and, for each pair of alive bars, whether its product is nonzero."""
        F = self.F
        E, T = F.edges_upto(t), F.tris_upto(t)
        alive = [i for i, b in enumerate(bars) if b.birth <= t < b.death]
        extra = {}
        rank = 0
        rows = []
        for ii, i in enumerate(alive):
            for j in alive[ii:]:
                vec = self.product(masks[i], masks[j])
                nz = bool(self.reduce(self._restrict(vec, T), E, T, {}))
                y = self.reduce(self._restrict(vec, T), E, T, extra)
                if y:
                    extra[min(y)] = y
                    rank += 1
                rows.append((i, j, nz))
        return rank, rows


@dataclass
class CupResult:
    threshold: float
    dgm0: np.ndarray                      # (k, 2) H0 bars (zero-length ones dropped)
    dgm1: np.ndarray                      # (k, 2) H1 bars, longest first
    bars: list = field(repr=False)        # H1 Bar objects in the order of dgm1 (with cocycles)
    used: list = field(repr=False)        # indices into bars of the generators used for the products
    cup: np.ndarray = None                # (k, 2) barcode of the cup image  I = im(H1 x H1 -> H2)
    cup_pairs: list = None                # for each cup bar: (i, j) of the generator that carries it (indices into bars)
    pairs: list = None                    # dicts {i, j, birth, death}: [alpha_i u alpha_j] != 0 on [birth, death)
    F: Flag2 = field(default=None, repr=False)
    engine: CupEngine = field(default=None, repr=False)
    _masks: list = field(default=None, repr=False)
    method: str = "reference"             # 'fast' (H2-guided) or 'reference'
    candidates: int = None                # fast: number of pairs that had to be formed

    def table(self, t):
        """(rank of the cup image at t, [(i, j, nonzero)] for the alive generator pairs; i, j index bars)"""
        sub = [self.bars[i] for i in self.used]
        if self._masks is None:
            self._masks = [self.engine.mask(b) for b in sub]
        rank, rows = self.engine.table(sub, self._masks, t)
        return rank, [(self.used[i], self.used[j], nz) for i, j, nz in rows]

    def cocycle(self, i):
        """representative cocycle of H1 bar i as an array of edges (u, v)"""
        return self.F.edge_pairs(self.bars[i].cocycle)


def _value(F, top):
    return float(F.tv[top]) if top < F.T else INF


def cup_persistence(X=None, D=None, edges=None, n=None, threshold=None, min_persistence=0.0, pairs=True,
                    method="auto", h2=None, het_dir=None):
    """Persistent cup products H^1 x H^1 -> H^2 of a Vietoris-Rips (or flag) filtration over F2.

    X: points (n, d) | D: distance matrix (n, n) | edges=(rows, cols, vals) with n: a flag filtration.
    threshold: largest scale (default: enclosing radius for X / D, the largest edge value for edges).
    min_persistence: only H1 bars longer than this generate products (0: all, the exact image).
    method: 'fast' = guided by the H2 barcode (cupbar.fast; exact), 'reference' = every overlapping pair,
            'auto' = fast when an H2 barcode is given or can be computed (HET, else Ripser), else reference.
    h2: the H2 barcode (k, 2) of the same filtration, if already known (e.g. hettda's res.dgms[2]).
    """
    if edges is not None:
        r, c, w = (np.asarray(a) for a in edges)
        if n is None:
            n = int(max(r.max(), c.max())) + 1 if len(r) else 0
        thr = float(w.max()) if threshold is None and len(w) else float(threshold or 0.0)
        keep = w <= thr
        r, c, w = r[keep], c[keep], w[keep]
    else:
        n, r, c, w, thr = vr_edges(X, D, threshold)
    F = Flag2(n, r, c, w)
    coh = persistent_cohomology(F)

    h0 = [(b.birth, b.death) for b in coh.h0 if b.death > b.birth]
    bars = [b for b in coh.h1 if b.death > b.birth]
    bars.sort(key=lambda b: (-(b.death - b.birth), b.birth))
    used = [i for i, b in enumerate(bars) if b.death - b.birth > min_persistence]
    sub = [bars[i] for i in used]

    eng = CupEngine(F, coh)
    if method not in ("auto", "fast", "reference"):
        raise ValueError("method: 'auto', 'fast' or 'reference'")
    if method != "reference" and h2 is None:
        from .fast import h2_barcode
        h2 = h2_barcode(n, r, c, w, het_dir=het_dir)
        if h2 is None and method == "fast":
            raise RuntimeError("method='fast' needs the H2 barcode: pass h2=..., or install HET (het_dir) or ripser")
    cup, cup_pairs, pr, masks, ncand = [], [], None, None, None
    if method != "reference" and h2 is not None:
        from .fast import FastCup
        fc = FastCup(eng, sub, h2)
        ncand = fc.n_candidates
        for f in fc.image_bars():
            cup.append((f["birth"], f["death"]))
            cup_pairs.append((used[f["i"]], used[f["j"]]))
        if pairs:
            pr = [{"i": used[f["i"]], "j": used[f["j"]], "birth": f["birth"], "death": f["death"]}
                  for f in fc.pair_bars()]
        used_method = "fast"
    else:
        masks = [eng.mask(b) for b in sub]
        for f in eng.image_bars(sub, masks):
            b, d = float(F.tv[f["birth_tri"]]), _value(F, f["top"])
            if d > b:
                cup.append((b, d))
                cup_pairs.append((used[f["i"]], used[f["j"]]))
        if pairs:
            pr = []
            for f in eng.pair_bars(sub, masks):
                b, d = float(F.tv[f["birth_tri"]]), _value(F, f["top"])
                if d > b:
                    pr.append({"i": used[f["i"]], "j": used[f["j"]], "birth": b, "death": d})
        used_method = "reference"

    def arr(x):
        return np.array(x, dtype=float).reshape(-1, 2)

    order = np.argsort([-(d - b) for b, d in cup], kind="stable") if cup else []
    if pr is not None:
        pr.sort(key=lambda p: (-(p["death"] - p["birth"]), p["i"], p["j"]))
    return CupResult(threshold=thr, dgm0=arr(sorted(h0, key=lambda x: -(x[1] - x[0]))),
                     dgm1=arr([(b.birth, b.death) for b in bars]), bars=bars, used=used,
                     cup=arr([cup[k] for k in order]), cup_pairs=[cup_pairs[k] for k in order],
                     pairs=pr, F=F, engine=eng, _masks=masks, method=used_method, candidates=ncand)
