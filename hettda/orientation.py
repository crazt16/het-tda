"""퍼시스턴트 Stiefel-Whitney 류 w1: 데이터가 놓인 다양체가 방향을 가질 수 있는가.

점마다 이웃의 주성분(local PCA)으로 접공간의 정규직교 기저 P_x (D x d)를 구하고, 변 xy마다 두 기저 사이의 전이
P_x^T P_y 의 행렬식 부호로 1-코체인 w(xy) = [det < 0] 을 만듭니다. 기저의 방향을 점마다 바꿔도 w는 코경계만큼만
바뀌므로, w가 코사이클인 스케일에서 그 클래스 [w] in H^1(K_t; F2) 가 접다발의 첫 Stiefel-Whitney 류이고,
[w] != 0 이면 방향을 줄 수 없습니다(뫼비우스 띠, 클라인 병, RP^2). 뫼비우스 띠처럼 H^2 = 0 인 경우는
Sq^1 (= w1 u ., Wu 공식)로는 보이지 않지만 여기서는 보입니다.

필트레이션: 변 xy 의 값 = max(|x - y|, gamma * ||Pi_x - Pi_y||) (Pi 는 접공간으로의 사영, 노름은 가장 큰 주각의
사인). gamma > 0 이면 접공간이 많이 다른 점끼리는 늦게 이어져 w가 더 오래 코사이클로 남습니다 (Tinarrage의
들어 올린 필트레이션과 같은 생각). 계산:
  * [w] 가 0이 아니게 되는 스케일 t0: 변을 값 순서로 넣으며 패리티 union-find 로 홀수 사이클이 처음 닫히는 변.
  * w가 코사이클인 범위 [0, t_bad): 세 변의 w 합이 홀수인 삼각형이 처음 생기는 값.
  * t0 < t_bad 이면 w1 != 0 이 [t0, t_bad) 에서 성립하고(제한 사상으로 위쪽으로 이어짐), 그 홀수 사이클(방향이
    뒤집히는 고리)을 돌려 줍니다.
"""
import time

import numpy as np


def tangent_frames(X, d=None, k=None):
    """(P, d, quality): P (n, D, d) 점마다 접공간의 정규직교 기저, d 내재 차원 (None이면 점마다 국소 분산의 90%를
    설명하는 주성분 수의 최빈값), quality: 점마다 lambda_(d+1) / lambda_d (작을수록 국소적으로 d차원 평면에 가까움)"""
    from scipy.spatial import cKDTree
    X = np.asarray(X, float)
    n, D = X.shape
    k = int(k or max(12, 4 * (d or 2)))
    k = min(k, n)
    _, nb = cKDTree(X).query(X, k=k)
    Y = X[nb] - X[nb].mean(axis=1, keepdims=True)                 # (n, k, D)
    _, sv, Vt = np.linalg.svd(Y, full_matrices=False)            # sv (n, min(k, D)), Vt (n, min, D)
    lam = sv ** 2
    if d is None:
        frac = np.cumsum(lam, axis=1) / np.maximum(lam.sum(axis=1, keepdims=True), 1e-300)
        dd = np.argmax(frac >= 0.9, axis=1) + 1          # fewest components with 90% of the local variance
        d = int(np.bincount(dd).argmax())
    P = np.transpose(Vt[:, :d, :], (0, 2, 1))                    # (n, D, d)
    q = (lam[:, d] if lam.shape[1] > d else np.zeros(n)) / np.maximum(lam[:, d - 1], 1e-300)
    return P, d, q


def _edge_data(X, P, thr, gamma):
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    pairs = tree.query_pairs(thr, output_type="ndarray")
    if not len(pairs):
        return pairs, np.zeros(0), np.zeros(0)
    a, b = pairs[:, 0], pairs[:, 1]
    dist = np.linalg.norm(X[a] - X[b], axis=1)
    G = np.einsum("nDi,nDj->nij", P[a], P[b])                    # transitions P_a^T P_b (m, d, d)
    det = np.linalg.det(G)
    if gamma > 0:
        # ||Pi_a - Pi_b|| = sin of the largest principal angle = sqrt(1 - smallest singular value^2 of G)
        smin = np.linalg.svd(G, compute_uv=False)[:, -1]
        tdist = np.sqrt(np.clip(1.0 - smin ** 2, 0.0, 1.0))
        val = np.maximum(dist, gamma * tdist)
    else:
        val = dist
    keep = val <= thr
    return pairs[keep], val[keep], det[keep]


def _first_bad(n, pairs, val, w, upto, budget):
    """smallest value of a triangle with odd w among the triangles with value <= upto (None: none)"""
    from .cupbar.flagk import FlagK
    sel = val <= upto
    if sel.sum() < 3:
        return None
    a, b, v = pairs[sel, 0], pairs[sel, 1], val[sel]
    F = FlagK(n, a, b, v, top=2, budget=budget)
    if F.count(2) == 0:
        return None
    key = np.minimum(a, b) * n + np.maximum(a, b)
    o = np.argsort(key)
    fk = F.S[1][:, 0] * n + F.S[1][:, 1]
    om = w[sel][o][np.searchsorted(key[o], fk)].astype(np.int8)
    odd = (om[F.faces(2, (0,))] ^ om[F.faces(2, (1,))] ^ om[F.faces(2, (2,))]).astype(bool)
    return float(F.v[2][odd].min()) if odd.any() else None


def orientability(res=None, X=None, d=None, k=None, gamma=0.0, threshold=None, budget=20_000_000):
    """res (hettda.Result, 점구름) 또는 X -> dict
      'dim'         : 내재 차원 d
      'w1'          : (t0, t_end): [t0, t_end)에서 w1 != 0 (방향을 줄 수 없음). t_end None: checked_until까지는
                      확인됨. 없으면 None
      'orientable'  : False (w1 != 0 구간이 있음) | True (w가 코사이클인 범위에서 [w] = 0) | None (budget 때문에
                      t0까지의 삼각형을 다 확인하지 못했거나, 그래프가 이어지기도 전에 부호가 안 맞는 삼각형이 나옴:
                      특이점이 섞였거나 d가 틀린 경우)
      'valid_until' : w가 코사이클인 범위의 끝 (세 변의 부호가 안 맞는 첫 삼각형의 값). 확인한 범위 안에서 못 찾으면 inf
      'checked_until': 삼각형을 확인한 스케일 (단체 후보가 budget을 넘으면 그 아래에서 멈춤)
      'connected_at': 그래프가 마지막 연결 성분 수에 이르는 스케일 (최소 신장 나무의 가장 긴 변)
      'cycle'       : 방향이 뒤집히는 고리 (점 번호 순서), 'edges', 'quality' (국소 평면성, 작을수록 좋음), 't'
    k: local PCA 이웃 수 (기본 max(12, 4d)), gamma: 접공간 거리의 가중치 (0: 보통 VR), threshold: 스케일 상한."""
    t_start = time.perf_counter()
    if res is not None:
        if res.points is None:
            raise ValueError("방향성은 점 좌표가 필요합니다 (점구름 또는 시계열 임베딩).")
        X = res.points
        if threshold is None:
            # w1 lives in H^1: it can only be nonzero while some H^1 class is alive
            threshold = float(res.threshold)
            if len(res.dgms) > 1 and len(res.dgms[1]) and np.isfinite(res.dgms[1][:, 1]).all():
                threshold = min(threshold, float(res.dgms[1][:, 1].max()))
    X = np.asarray(X, float)
    n = len(X)
    P, d, qual = tangent_frames(X, d, k)
    if threshold is None:
        from scipy.spatial import cKDTree
        threshold = float(np.max(cKDTree(X).query(X, k=min(n, 2))[0][:, -1]) * 8)
    pairs, val, det = _edge_data(X, P, float(threshold), float(gamma))
    o = np.argsort(val, kind="stable")
    pairs, val, det = pairs[o], val[o], det[o]
    w = (det < 0).astype(np.int8)
    # [w] != 0 on the graph: parity union-find, the first edge that closes an odd cycle
    parent = list(range(n))
    par = [0] * n
    size = [1] * n

    def find(x):
        p = 0
        while parent[x] != x:
            p ^= par[x]
            x = parent[x]
        return x, p
    tree = [[] for _ in range(n)]
    t0, conflict = None, None
    for e, (a, b) in enumerate(pairs.tolist()):
        we = int(w[e])
        ra, pa = find(a)
        rb, pb = find(b)
        if ra != rb:
            if size[ra] > size[rb]:
                ra, rb = rb, ra
            parent[ra] = rb
            par[ra] = pa ^ pb ^ we
            size[rb] += size[ra]
            tree[a].append(b)
            tree[b].append(a)
        elif pa ^ pb ^ we:
            t0, conflict = float(val[e]), (a, b)
            break
    # the cocycle condition: triangles in growing windows until a bad one, the target, or the budget
    from .cupbar.flagk import TooLarge
    target = float(threshold)
    s_ = float(np.quantile(val, 0.002)) if len(val) else target
    checked, t_bad = 0.0, None
    while True:
        s_ = min(max(s_, 1e-12), target)
        try:
            tb = _first_bad(n, pairs, val, w, s_, budget)
        except TooLarge:
            break
        checked = s_
        if tb is not None:
            t_bad = tb
            break
        if s_ >= target:
            break
        s_ = s_ * 1.6 if t0 is None or s_ >= t0 else min(t0, s_ * 1.6)
    t_bad_v = np.inf if t_bad is None else t_bad
    cycle = None
    w1 = None
    if t0 is not None and t0 < t_bad_v and checked >= t0:
        w1 = (t0, t_bad)              # t_bad None: no bad triangle up to checked_until
        a, b = conflict
        prev = {a: None}
        stack = [a]
        while stack:
            x = stack.pop()
            if x == b:
                break
            for y in tree[x]:
                if y not in prev:
                    prev[y] = x
                    stack.append(y)
        path = [b]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        cycle = path[::-1]
    # the scale where the graph reaches its final components: a bad triangle before it means the frames
    # already disagree at the sampling scale (a singular set, or the wrong d), so "orientable" would be vacuous
    t_conn = 0.0
    if len(val):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import minimum_spanning_tree
        T = minimum_spanning_tree(coo_matrix((val + 1e-12, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr())
        t_conn = float(T.data.max()) - 1e-12 if T.nnz else 0.0
    if w1 is not None:
        orient = False
    elif t0 is None or t_bad_v <= t0:
        # [w] = 0 wherever w is a cocycle (within the range searched), if that range reaches past the sampling scale
        orient = True if t_bad_v > t_conn else None
    else:
        orient = None                 # a conflict at t0, but the triangles up to t0 could not all be checked
    return {"dim": d, "w1": w1, "orientable": orient, "valid_until": t_bad_v, "checked_until": checked,
            "connected_at": t_conn, "cycle": cycle, "edges": int(len(val)), "quality": float(np.median(qual)),
            "t": time.perf_counter() - t_start}
