"""다이어그램 사이의 거리: bottleneck, q-Wasserstein (바닥 거리는 L∞)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree


def _split(dgm):
    d = np.asarray(dgm, float).reshape(-1, 2)
    inf = np.isinf(d[:, 1])
    fin = d[~inf]
    fin = fin[fin[:, 1] > fin[:, 0]]
    return fin, np.sort(d[inf, 0])


def _essential_cost(ea, eb, q):
    """죽지 않는 막대끼리: birth를 정렬해 짝지음. 개수가 다르면 inf."""
    if len(ea) != len(eb):
        return np.inf
    if not len(ea):
        return 0.0
    diff = np.abs(ea - eb)
    return float(diff.max()) if q is None else float((diff ** q).sum())


def _top(d, k):
    """persistence가 큰 k개와, 버린 것들의 최대 persistence/2 (오차 상한)."""
    if len(d) <= k:
        return d, 0.0
    pz = d[:, 1] - d[:, 0]
    o = np.argsort(-pz)
    return d[o[:k]], float(pz[o[k]] / 2)


def _saturates(n_left, must, rows, cols, n_right):
    """왼쪽 must 꼭짓점을 모두 덮는 매칭이 있는가."""
    if not must.any():
        return True
    keep = must[rows]
    idx = np.cumsum(must) - 1
    r = idx[rows[keep]]
    c = cols[keep]
    k = int(must.sum())
    if len(r) == 0:
        return False
    G = csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(k, n_right))
    return bool((maximum_bipartite_matching(G, perm_type="column") >= 0).all())


def bottleneck(A, B, max_points=3000, return_error=False):
    """bottleneck 거리 (L∞). 죽지 않는 막대는 birth끼리 짝짓고, 개수가 다르면 inf.
    점이 max_points보다 많은 다이어그램은 persistence가 큰 것만 쓰며, 그때의 오차 상한을 return_error로 돌려줍니다."""
    a, ea = _split(A)
    b, eb = _split(B)
    ess = _essential_cost(ea, eb, None)
    a, e1 = _top(a, max_points)
    b, e2 = _top(b, max_points)
    err = e1 + e2
    pa = (a[:, 1] - a[:, 0]) / 2
    pb = (b[:, 1] - b[:, 0]) / 2
    hi = max(pa.max() if len(a) else 0.0, pb.max() if len(b) else 0.0)
    if hi == 0 or not np.isfinite(ess):
        return (float(ess), err) if return_error else float(ess)
    if not len(a) or not len(b):
        val = max(hi, ess)
        return (float(val), err) if return_error else float(val)
    ta, tb = cKDTree(a), cKDTree(b)

    def feasible(delta):
        # delta 안의 A-B 쌍 그래프에서, persistence/2 > delta 인 점을 양쪽 모두 덮는 매칭이 있는가
        # (Mendelsohn-Dulmage: 한쪽씩 덮는 매칭이 각각 있으면 둘 다 덮는 매칭이 있다)
        ma, mb = pa > delta, pb > delta
        if not ma.any() and not mb.any():
            return True
        M = ta.sparse_distance_matrix(tb, delta * (1 + 1e-12), p=np.inf, output_type="coo_matrix")
        rows, cols = M.row, M.col
        return _saturates(len(a), ma, rows, cols, len(b)) and _saturates(len(b), mb, cols, rows, len(a))

    lo = 0.0  # 불가능 (또는 0)
    if feasible(0.0):
        val = 0.0
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-13 * max(1.0, hi):
                break
        # 답은 후보값(쌍 거리 또는 persistence/2) 가운데 (lo, hi] 에 있는 가장 작은 것
        cand = [x for x in np.concatenate([pa, pb]) if lo < x <= hi]
        M = ta.sparse_distance_matrix(tb, hi, p=np.inf, output_type="coo_matrix")
        cand.extend(M.data[(M.data > lo)].tolist())
        val = min(cand) if cand else hi
    val = max(val, ess)
    return (float(val), err) if return_error else float(val)


def wasserstein(A, B, q=2, max_points=1500, return_error=False):
    """q-Wasserstein 거리 (바닥 거리 L∞, 대각선으로 보내는 비용 = persistence/2).
    점이 max_points보다 많으면 persistence가 큰 것만 씁니다."""
    a, ea = _split(A)
    b, eb = _split(B)
    ess = _essential_cost(ea, eb, q)
    if not np.isfinite(ess):
        return (np.inf, 0.0) if return_error else np.inf
    a, e1 = _top(a, max_points)
    b, e2 = _top(b, max_points)
    n, m = len(a), len(b)
    tot = ess
    if n + m:
        C = np.zeros((n + m, n + m))
        if n and m:
            C[:n, :m] = np.abs(a[:, None, :] - b[None, :, :]).max(axis=2) ** q
        if n:
            C[:n, m:] = (((a[:, 1] - a[:, 0]) / 2) ** q)[:, None]
        if m:
            C[n:, :m] = (((b[:, 1] - b[:, 0]) / 2) ** q)[None, :]
        r, c = linear_sum_assignment(C)
        tot += float(C[r, c].sum())
    val = tot ** (1.0 / q)
    return (float(val), e1 + e2) if return_error else float(val)


def pairwise(dgm_list, metric="bottleneck", q=2):
    """다이어그램 목록의 쌍별 거리 행렬."""
    k = len(dgm_list)
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = bottleneck(dgm_list[i], dgm_list[j]) if metric == "bottleneck" else wasserstein(dgm_list[i], dgm_list[j], q)
    return M
