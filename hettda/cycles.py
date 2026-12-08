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


def trimmed_edges(res, threads=0):
    """H0, H1을 보존하도록 다듬은 변 목록 (n, u, v, w)."""
    n, u, v, w = edge_list(res)
    if len(u) > 2000:
        keep, _ = hetpy.trim(n, u, v, w, 1, "cumulative", threads=threads)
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
