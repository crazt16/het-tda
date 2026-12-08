"""H1 막대의 대표 사이클 (정확).

HET의 변 다듬기는 H0, H1을 보존하는 부분복합체를 남기므로, 다듬은 복합체의 사이클은 원래 복합체에서도 같은
(birth, death)의 대표입니다. 다듬은 복합체에서 삼각형 경계 행렬을 축약해(het/cyc.cpp):
  - birth 변을 지나는 가장 짧은 닫힌 길이 'b에서 태어나 d에서 죽는다'는 조건을 만족하면 그 길을,
  - 아니면 죽음 삼각형의 축약된 열(정확한 대표지만 닫힌 길 여러 개의 합일 수 있음)을 돌려줍니다.
"""
import ctypes
import os

import numpy as np

import hetpy

_lib = None


def _load():
    global _lib
    if _lib is None:
        path = hetpy.lib_path("libhetcyc")
        if not os.path.exists(path):
            raise RuntimeError("대표 사이클 라이브러리(libhetcyc)가 없습니다. ./build.sh 를 먼저 실행하세요.")
        _lib = ctypes.CDLL(path)
        _lib.het_h1_rep.restype = ctypes.c_int
        _lib.het_hk_rep.restype = ctypes.c_int
    return _lib


def edge_list(res):
    """Result -> (n, u, v, w): 스케일 상한 이하의 모든 변."""
    if res.edges is not None:
        u, v, w = res.edges
        return res.n, np.asarray(u, np.int32), np.asarray(v, np.int32), np.asarray(w, float)
    if res.points is not None:
        u, v, w = hetpy.edges_points(res.points, res.threshold)
        return res.n, u, v, w
    D = res.D
    iu = np.triu_indices(res.n, 1)
    w = D[iu]
    m = w <= res.threshold
    return res.n, iu[0][m].astype(np.int32), iu[1][m].astype(np.int32), np.ascontiguousarray(w[m])


def trimmed_edges(res, threads=0, dim=1):
    """H0..H_dim 을 보존하도록 다듬은 변 목록 (n, u, v, w)."""
    n, u, v, w = edge_list(res)
    if len(u) > 2000:
        keep, _ = hetpy.trim(n, u, v, w, max(1, int(dim)), "cumulative", threads=threads)
        keep = np.asarray(keep, bool)
        u, v, w = u[keep], v[keep], w[keep]
    return n, np.ascontiguousarray(u, np.int32), np.ascontiguousarray(v, np.int32), np.ascontiguousarray(w, np.float64)


def h1_cycle(res, bar_index, edges=None, max_entries=300_000_000):
    """res.dgms[1][bar_index] 의 대표 사이클.
    반환: {'birth', 'death', 'kind': 'loop' | 'chain' | None, 'vertices': 닫힌 길의 꼭짓점 순서 (loop일 때),
           'edges': [[a, b], ...] (꼭짓점 번호는 분석에 쓴 점 기준), 'length', 'note'}"""
    dg = res.dgms[1]
    b, d = float(dg[bar_index, 0]), float(dg[bar_index, 1])
    n, u, v, w = edges if edges is not None else trimmed_edges(res)
    M = len(u)
    out = {"birth": b, "death": d, "kind": None, "vertices": [], "edges": [], "length": 0.0, "note": "", "graph_edges": int(M)}
    oe = np.empty(max(M, 1), np.int32)
    op = np.empty(max(M, 1), np.int32)
    k = ctypes.c_int(0)
    I, Dp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
    st = _load().het_h1_rep(int(n), int(M), u.ctypes.data_as(I), v.ctypes.data_as(I), w.ctypes.data_as(Dp),
                            ctypes.c_double(b), ctypes.c_double(d), ctypes.c_longlong(max_entries),
                            oe.ctypes.data_as(I), op.ctypes.data_as(I), ctypes.byref(k))
    if st == -1:
        out["note"] = "이 막대의 죽음까지 삼각형이 너무 많아 대표 사이클을 구하지 못했습니다. 스케일 상한을 낮추거나 표본을 줄여 보세요."
        return out
    if st == 0:
        out["note"] = "이 막대에 해당하는 변을 찾지 못했습니다."
        return out
    e = oe[:k.value]
    out["edges"] = np.c_[u[e], v[e]].tolist()
    out["length"] = float(w[e].sum())
    if st == 1:
        out["kind"] = "loop"
        out["vertices"] = op[:k.value].tolist()
    else:
        out["kind"] = "chain"
        out["note"] = ("가장 짧은 닫힌 길은 이 막대와 다른 시점에 죽어서, 죽음 삼각형에서 얻은 정확한 대표를 보여 줍니다. "
                       "닫힌 길 여러 개의 합일 수 있습니다.")
    return out


def h0_component(res, bar_index):
    """H0 막대 (0, d): d에서 다른 성분에 합쳐지는 성분(둘 중 작은 쪽)의 꼭짓점들과 그 둘을 잇는 변."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    dg = res.dgms[0]
    b, d = float(dg[bar_index, 0]), float(dg[bar_index, 1])
    n, u, v, w = edge_list(res)
    out = {"dim": 0, "birth": b, "death": d, "kind": None, "vertices": [], "edges": [], "simplices": [], "length": 0.0, "note": ""}
    if not len(u):
        out["note"] = "변이 없습니다."
        return out
    eps = 1e-300
    T = minimum_spanning_tree(coo_matrix((np.maximum(w, eps), (u, v)), shape=(n, n)).tocsr()).tocoo()
    tw = np.where(T.data <= eps, 0.0, T.data)
    if np.isinf(d):
        m = np.ones(len(tw), bool)
        nc, lab = connected_components(coo_matrix((np.ones(m.sum()), (T.row[m], T.col[m])), shape=(n, n)), directed=False)
        # 죽지 않는 성분들 가운데 (bar_index 순서로) 하나: 큰 것부터
        sizes = np.bincount(lab)
        ess = np.nonzero(np.isinf(dg[:, 1]))[0]
        which = int(np.searchsorted(ess, bar_index))
        comp = np.argsort(-sizes)[min(which, nc - 1)]
        vs = np.nonzero(lab == comp)[0]
        out.update(kind="component", vertices=vs.tolist(), simplices=[[int(x)] for x in vs],
                   note=f"스케일 상한까지 남는 성분입니다 (점 {len(vs)}개).")
        return out
    hit = np.nonzero(tw == d)[0]
    if not len(hit):
        out["note"] = "이 막대의 death 값을 가진 변을 찾지 못했습니다."
        return out
    e = int(hit[0])
    m = tw < d
    nc, lab = connected_components(coo_matrix((np.ones(m.sum()), (T.row[m], T.col[m])), shape=(n, n)), directed=False)
    a, c = int(T.row[e]), int(T.col[e])
    sa, sc = int((lab == lab[a]).sum()), int((lab == lab[c]).sum())
    side = a if sa <= sc else c
    vs = np.nonzero(lab == lab[side])[0]
    out.update(kind="component", vertices=vs.tolist(), simplices=[[int(x)] for x in vs], edges=[[a, c]], length=d,
               note=f"점 {len(vs)}개의 성분이 스케일 {d:.4g}에서 이 변으로 다른 성분(점 {max(sa, sc)}개)에 합쳐집니다.")
    return out


def hk_cycle(res, dim, bar_index, edges=None, max_simplices=20_000_000):
    """res.dgms[dim][bar_index] (dim >= 2) 의 대표 사이클: dim-단체들의 목록."""
    dg = res.dgms[dim]
    b, d = float(dg[bar_index, 0]), float(dg[bar_index, 1])
    n, u, v, w = edges if edges is not None else trimmed_edges(res, dim=dim)
    out = {"dim": int(dim), "birth": b, "death": d, "kind": None, "vertices": [], "edges": [], "simplices": [], "length": 0.0,
           "note": "", "graph_edges": int(len(u))}
    I, Dp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
    cap = 4_000_000
    buf = np.empty(cap, np.int32)
    k = ctypes.c_longlong(0)
    st = _load().het_hk_rep(int(n), int(len(u)), u.ctypes.data_as(I), v.ctypes.data_as(I), w.ctypes.data_as(Dp), int(dim),
                            ctypes.c_double(b), ctypes.c_double(d), ctypes.c_longlong(max_simplices),
                            buf.ctypes.data_as(I), ctypes.c_longlong(cap), ctypes.byref(k))
    if st in (-1, -2):
        out["note"] = (f"이 막대의 죽음까지 {dim + 1}차원 단체가 너무 많아 대표 사이클을 구하지 못했습니다. "
                       "스케일 상한을 낮추거나 표본을 줄여 보세요.")
        return out
    if st == 0:
        out["note"] = "이 막대에 해당하는 단체를 찾지 못했습니다."
        return out
    S = buf[:k.value * (dim + 1)].reshape(-1, dim + 1)
    E = set()
    for a in range(dim + 1):
        for c in range(a + 1, dim + 1):
            E.update(zip(S[:, a].tolist(), S[:, c].tolist()))
    out.update(kind="chain" if st == 2 else "essential", simplices=S.tolist(), edges=[list(e) for e in sorted(E)],
               vertices=sorted(set(S.ravel().tolist())))
    if st == 3:
        out["note"] = "스케일 상한까지 죽지 않는 막대입니다. 그 클래스를 만드는 사이클 하나를 보여 줍니다."
    return out


def cycle(res, dim, bar_index, edges=None):
    """차수에 맞는 대표: H0 성분, H1 닫힌 길, H2 이상은 단체들의 사이클."""
    dim = int(dim)
    if dim == 0:
        return h0_component(res, bar_index)
    if dim == 1:
        c = h1_cycle(res, bar_index, edges=edges)
        c["dim"] = 1
        c["simplices"] = c["edges"]
        return c
    return hk_cycle(res, dim, bar_index, edges=edges)
