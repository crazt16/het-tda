"""퍼시스턴트 국소 호몰로지: 점마다 그 근처가 몇 차원 다양체처럼 생겼는지, 아니면 특이점(분기, 교차, 꼭짓점)인지.

점 x에서의 국소 호몰로지 H_*(X, X - x)는 x 근처 모양을 구분합니다: k차원 다양체의 안쪽 점이면 차수 k에서만 F, 경계 점이면
0, Y자 분기점이면 H_1 = F^2, 두 평면이 만나는 선 위면 H_2 = F^3 ... (링크 L에 대해 H_k = H~_{k-1}(L)).

계산 (점 x, 반지름 r < s, 스케일 상한 eps):
  B = {y : d(x, y) <= s},  A = {y in B : d(x, y) >= r}  (바깥 껍질)
  B의 Vietoris-Rips 필트레이션에 꼭짓점 w 하나를 더하고 A의 점들과 값 0인 변으로 잇습니다. flag 복합체는
      flag(B + w) = VR_e(B)  u  Cone(VR_e(A))
  이고, 그 축소 호몰로지는 상대 호몰로지 H_*(VR_e(B), VR_e(A)) 입니다(원뿔 구성). 그래서 HET의 flag PH 한 번이
  상대 퍼시스턴트 호몰로지를 정확히 줍니다(H_0의 죽지 않는 막대 하나를 빼면 축소).
줄이기 (둘 다 결과를 바꾸지 않음): 상대 사슬 C(B)/C(A)의 생성원은 안쪽 점(d < r)을 가진 단체뿐이고, 그 꼭짓점은 모두
  d < r + eps 안에 있습니다(절단). 그래서 s = r + eps면 충분하고, A의 두 점을 잇는 변 중 공통 안쪽 이웃이 없는 변과 안쪽 이웃이
  없는 A의 점은 어떤 생성원에도 들지 않으므로 뺍니다. 두 경우 모두 상대 사슬 복합체가 그대로라 다이어그램이 같습니다.
요약: 창 [window * eps, eps] 동안 사는 막대 수(퍼시스턴트 베티수)를 차수별로 셉니다. 잡음 막대는 창 안에서 죽습니다.
  betti = e_k        -> k차원 다양체의 안쪽 점      (type 'k')
  betti = 0          -> 경계 점이거나 비어 있음      (type 'boundary')
  그 밖              -> 특이점                       (type 'singular'), score = min_k |betti - e_k|_1
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

import hetph


@dataclass
class LocalResult:
    centers: np.ndarray            # 국소 호몰로지를 계산한 점들의 번호
    r: float
    s: float
    eps: float
    window: float
    betti: np.ndarray              # (점 수, maxdim + 1) 창 [window*eps, eps] 동안 사는 막대 수
    types: list                    # '0', '1', '2', ... (다양체 차원) | 'boundary' | 'singular'
    score: np.ndarray              # 다양체 모양에서 벗어난 정도: min_k |betti - e_k|_1 (다양체 점 0)
    ball: np.ndarray               # 공 B_s(x) 안의 점 수
    dgms: list = field(default=None, repr=False)   # keep_diagrams: 점마다 차수별 상대 다이어그램
    t: float = 0.0
    index: np.ndarray = None       # res로 불렀을 때: centers의 원래 번호 (서브샘플 전 행 번호)

    def counts(self):
        u, c = np.unique(self.types, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))


def suggest_radius(X=None, D=None, k=8, factor=4.0):
    """기본 반지름: (k번째 이웃까지 거리의 95 백분위) x factor. 창 [eps/2, eps]가 점 간격보다 충분히 커야 국소 특징이
    창을 가로질러 삽니다 (곡선, 곡면에서 factor 4로 확인). 3차원 덩어리의 안쪽은 VR 복합체가 메워지는 스케일이 커서 상대 H3
    막대가 창보다 늦게 태어납니다: window를 0.85쯤으로 올리고 factor를 2쯤으로 줄이세요 (공이 작아야 계산이 됩니다)."""
    n = len(X) if X is not None else np.shape(D)[0]
    if n < 2:
        raise ValueError("점이 2개 이상 있어야 반지름을 정할 수 있습니다 (r을 직접 주세요).")
    if X is not None:
        from scipy.spatial import cKDTree
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        dk = cKDTree(X).query(X, k=min(k + 1, len(X)))[0][:, -1]
    else:
        D = np.asarray(D, float)
        dk = np.sort(np.where(np.isfinite(D), D, np.inf), axis=1)[:, min(k, D.shape[0] - 1)]
    return float(factor * np.quantile(dk[np.isfinite(dk)], 0.95))


def _cone_edges(rows, cols, vals, d_center, r, eps, prune=True):
    """Edges of flag(B + w) for the ball B (local indices 0..m-1, VR edges <= eps, rows < cols in (row, col) order),
    w = m joined at 0 to A = {d >= r}.
    prune: drop the A-A edges without a common interior neighbour and the A points without an interior neighbour
    (they lie in no simplex of the relative chain complex C(B)/C(A), so the relative homology does not change).
    Returns (n_vertices, rows, cols, vals) with the kept points renumbered (w last)."""
    m = len(d_center)
    inner = d_center < r
    if prune and m:
        ii, jj = inner[rows], inner[cols]
        # interior neighbours of every A point, as bit rows over the interior points (64-bit words)
        I = np.flatnonzero(inner)
        pos = np.full(m, -1, np.int64)
        pos[I] = np.arange(len(I))
        W = max(1, (len(I) + 63) // 64)
        mix = ii != jj
        a_end = np.where(ii[mix], cols[mix], rows[mix])
        i_end = pos[np.where(ii[mix], rows[mix], cols[mix])]
        dense = np.zeros((m, 64 * W), bool)
        dense[a_end, i_end] = True
        bits = np.packbits(dense, axis=1, bitorder="little").view(np.uint64)      # (m, W)
        has_inner = bits.any(axis=1)
        aa = ~ii & ~jj
        keep = np.ones(len(rows), bool)
        if aa.any():
            ka = np.flatnonzero(aa)
            keep[ka] = (bits[rows[ka]] & bits[cols[ka]]).any(axis=1)
        rows, cols, vals = rows[keep], cols[keep], vals[keep]
        alive = inner | has_inner
    else:
        alive = np.ones(m, bool)
    new = np.full(m, -1, np.int64)
    kept = np.flatnonzero(alive)
    new[kept] = np.arange(len(kept))
    sel = alive[rows] & alive[cols]
    rows, cols, vals = new[rows[sel]], new[cols[sel]], vals[sel]
    k = len(kept)
    A = new[kept[d_center[kept] >= r]]                  # increasing
    # the apex edges {a, k}: k is the largest vertex, so {a, k} goes right after the edges {a, *} of the (lo, hi)
    # ordered input; the merged list is then in (lo, hi) order and flag_persistence does not sort it again
    at = np.searchsorted(rows, A, side="right") + np.arange(len(A))
    E = len(rows) + len(A)
    base = np.ones(E, bool)
    base[at] = False
    R = np.empty(E, np.int32)
    C = np.empty(E, np.int32)
    V = np.zeros(E)
    R[base], C[base], V[base] = rows, cols, vals
    R[at], C[at] = A, k
    return k + 1, R, C, V


def _relative_diagrams(n, rows, cols, vals, maxdim, threads):
    """reduced diagrams of the cone filtration = H_*(VR(B), VR(A))"""
    dg = hetph.flag_persistence(n, rows, cols, vals, maxdim=maxdim, threads=threads)
    dg = [np.asarray(d, float).reshape(-1, 2) for d in dg]
    ess = np.flatnonzero(np.isinf(dg[0][:, 1]))
    if len(ess):
        dg[0] = np.delete(dg[0], ess[0], axis=0)      # reduced homology
    return dg


def _centers_maxmin(n, dist_from, m, seed=0):
    from .pipeline import _maxmin
    return _maxmin(n, dist_from, min(int(m), n), seed)


def local_homology(res=None, X=None, D=None, r=None, s=None, eps=None, window=0.5, centers=None, maxdim=None,
                   keep_diagrams=False, threads=0, prune=True, seed=0):
    """점마다 퍼시스턴트 국소(상대) 호몰로지.

    res: hettda.Result (res.points 또는 res.D를 씁니다) | X: 점구름 | D: 거리행렬.
    r: 안쪽 반지름 (기본: suggest_radius), eps: VR 스케일 상한 (기본 r), s: 바깥 반지름 (기본 r + eps; 더 크게 해도
       결과는 같음 — 절단).
    window: 창 [window*eps, eps] 동안 사는 막대만 셉니다 (0..1).
    centers: 계산할 점 번호 배열 | 정수 m (maxmin 표본 m개) | None (전부).
    maxdim: 최고 차수 (기본: 좌표 차원, 최대 3; 거리행렬은 2).
    threads: 점들을 나눠 계산할 스레드 수 (0: CPU 코어 수). 점 하나의 계산은 HET 한 번(작은 복합체)입니다.
    """
    t0 = time.perf_counter()
    orig = None
    if res is not None:
        orig = getattr(res, "index", None)
        X = res.points
        D = None if X is not None else res.D
        if X is None and D is None:
            raise ValueError("국소 호몰로지에는 점 좌표나 거리행렬이 필요합니다 (그래프 flag 모드는 지원하지 않습니다).")
    if X is not None:
        X = np.ascontiguousarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        n = X.shape[0]
        if maxdim is None:
            maxdim = int(min(X.shape[1], 3))
    elif D is not None:
        D = np.asarray(D, float)
        n = D.shape[0]
        if maxdim is None:
            maxdim = 2
    else:
        raise ValueError("res, X, D 중 하나를 주세요.")
    if r is None:
        r = suggest_radius(X=X, D=D)
    r = float(r)
    eps = r if eps is None else float(eps)
    s = r + eps if s is None else max(float(s), r + eps)
    if not (0 < r < s and eps > 0 and 0 <= window < 1):
        raise ValueError("0 < r < s, eps > 0, 0 <= window < 1")

    if X is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(X)
        dist_from = lambda i: np.sqrt(((X - X[i]) ** 2).sum(axis=1))  # noqa: E731
    else:
        Dm = np.where(np.isfinite(D), D, np.inf)
        far = 2.0 * float(Dm[np.isfinite(Dm)].max(initial=1.0))
        dist_from = lambda i: np.where(np.isfinite(Dm[i]), Dm[i], far)  # noqa: E731   other components first

    if centers is None:
        centers = np.arange(n)
    elif np.ndim(centers) == 0:
        centers = _centers_maxmin(n, dist_from, int(centers), seed)
    centers = np.asarray(centers, dtype=np.int64).reshape(-1)
    if len(centers) and (centers.min() < 0 or centers.max() >= n):
        raise ValueError("centers: 0..n-1")

    # the eps-neighbourhood graph over the points of the balls only (U), upper triangle: for sorted ball indices the
    # induced edges come out as (row < col) in (row, col) order
    from scipy.sparse import csr_matrix
    few = 0 < len(centers) < n // 4
    if X is not None:
        if few:
            U = np.unique(np.concatenate([np.asarray(b, dtype=np.int64) for b in tree.query_ball_point(X[centers], s)]))
            XU = X[U]
            treeU = cKDTree(XU)
        else:
            U, XU, treeU = np.arange(n), X, tree
        P = treeU.query_pairs(eps, output_type="ndarray")
        lo_, hi_ = np.minimum(P[:, 0], P[:, 1]), np.maximum(P[:, 0], P[:, 1])
        w = np.sqrt(((XU[lo_] - XU[hi_]) ** 2).sum(axis=1))

        def ball(c):
            idx = np.asarray(treeU.query_ball_point(X[c], s, return_sorted=True), dtype=np.int64)
            return idx, np.sqrt(((XU[idx] - X[c]) ** 2).sum(axis=1))
    else:
        U = np.flatnonzero((Dm[centers] <= s).any(axis=0)) if few else np.arange(n)
        DU = Dm[np.ix_(U, U)]
        pos = np.full(n, -1, np.int64)
        pos[U] = np.arange(len(U))
        lo_, hi_ = np.nonzero(np.triu(DU <= eps, 1))
        w = DU[lo_, hi_]

        def ball(c):
            idx = np.flatnonzero(DU[pos[c]] <= s)
            return idx, DU[pos[c], idx]
    G = csr_matrix((w, (lo_, hi_)), shape=(len(U), len(U)))
    G.sum_duplicates()
    indptr, indices, gdata = G.indptr.astype(np.int64), G.indices.astype(np.int64), G.data
    local = threading.local()

    def induced(idx):
        """edges of G among the sorted vertices idx, as local (row < col) in (row, col) order"""
        loc = getattr(local, "loc", None)
        if loc is None:
            loc = local.loc = np.full(len(U), -1, np.int64)
        m_ = len(idx)
        st = indptr[idx]
        ln = indptr[idx + 1] - st
        tot = int(ln.sum())
        if tot == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        off = np.repeat(st - np.concatenate(([0], np.cumsum(ln)[:-1])), ln) + np.arange(tot)
        cg = indices[off]
        loc[idx] = np.arange(m_)
        lc = loc[cg]
        loc[idx] = -1
        k = lc >= 0
        return np.repeat(np.arange(m_), ln)[k], lc[k], gdata[off[k]]

    lo = window * eps

    def one(t):
        idx, dc = ball(int(centers[t]))
        nv, rr, cc, vv = _cone_edges(*induced(idx), dc, r, eps, prune=prune)
        dg = _relative_diagrams(nv, rr, cc, vv, maxdim, 1)
        b = [int(((d[:, 0] <= lo) & np.isinf(d[:, 1])).sum()) for d in dg[:maxdim + 1]]
        return len(idx), b, (dg if keep_diagrams else None)

    m = len(centers)
    betti = np.zeros((m, maxdim + 1), dtype=np.int64)
    size = np.zeros(m, dtype=np.int64)
    dgms = [None] * m if keep_diagrams else None
    nthr = max(1, min(int(threads) if threads else (os.cpu_count() or 1), m))

    def put(t, out):
        size[t], b, dg = out
        betti[t, :len(b)] = b
        if keep_diagrams:
            dgms[t] = dg

    if m:
        put(0, one(0))                   # first call in this thread: loads the engine before the workers start
    if nthr > 1 and m > 1:
        with ThreadPoolExecutor(max_workers=nthr) as ex:   # ctypes releases the GIL during HET's work
            for t, out in zip(range(1, m), ex.map(one, range(1, m))):
                put(t, out)
    else:
        for t in range(1, m):
            put(t, one(t))
    E = np.eye(maxdim + 1, dtype=np.int64)
    dist = np.abs(betti[:, None, :] - E[None, :, :]).sum(axis=2)       # |betti - e_k|_1 for every k
    score = dist.min(axis=1) if m else np.zeros(0, np.int64)
    types = []
    for t in range(m):
        if not betti[t].any():
            types.append("boundary")
        elif score[t] == 0:
            types.append(str(int(np.argmax(betti[t]))))
        else:
            types.append("singular")
    return LocalResult(centers=centers, r=r, s=s, eps=eps, window=window, betti=betti, types=types, score=score,
                       ball=size, dgms=dgms, t=time.perf_counter() - t0,
                       index=None if orig is None else np.asarray(orig)[centers])
