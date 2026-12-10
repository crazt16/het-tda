"""모든 차수의 cup product, k겹 곱, 퍼시스턴트 cup-length (F2 계수).

I^k_N = (양의 차수 클래스 k개의 곱)이 H^N 안에서 생성하는 부분 모듈의 바코드를 k = 2, 3, ...에 대해 구합니다
(H^p x I^(k-1)_(N-p) -> H^N 의 상). cup-length 함수 cl(a, b) = im(H*(K_b) -> H*(K_a)) 환의 cup-length 는
"I^k의 막대 중 [a, b]를 덮는 것이 있는 가장 큰 k" 입니다 (Contessoto, Memoli, Stefanou, Zhou의 persistent cup-length).
  * 토러스 T^2: 2, 3-토러스 T^3: 3 (세 고리의 곱 a u b u c 가 H^3 의 클래스), S^2 v S^1 v S^1: 1.
  * SO(3) = RP^3: x^3 != 0 이라 3.
계산은 HET로 다듬은 필트레이션(H0..H_maxdeg 보존)에서 합니다. 포함 사상이 H0..H_maxdeg 동형이고 제한은 환
준동형이라 곱 구조가 그대로입니다. 곱할 쌍은 HET의 H^N 바코드로 미리 고릅니다(cup과 같은 유도 매칭 논법).
"""
import time

import numpy as np

from . import cycles
from .cup import _sorted_edges, _trim2
from .cupbar.products import cup_length_persistence


def cup_length(res, maxdeg=None, kmax=None, min_persistence=0.0, trim=True, threads=0, threshold=None,
               budget=60_000_000):
    """res (hettda.Result) -> dict
      'images'     : {k: {N: (m, 2)}} I^k 의 차수 N 바코드 (k = 1은 H^N 자체)
      'max'        : 바코드가 하나라도 있는 가장 큰 k (전체에서의 최대 cup-length)
      'cup_length' : cl(a, b) 를 계산하는 함수 (b 생략 시 b = a)
      'grid'       : 스케일 격자와 그 위의 cl(a, b) 행렬 (a <= b), 그림용
      'edges', 'kept', 'simplices', 't'
    maxdeg: 곱이 떨어질 가장 높은 차수 (기본: res의 maxdim, 최소 2). kmax: 가장 큰 k (기본 maxdeg).
    min_persistence: 이보다 긴 막대만 인수로 씁니다 (0: 전부, 정확). threshold: 스케일 상한."""
    t0 = time.perf_counter()
    D = int(maxdeg if maxdeg is not None else max(2, len(res.dgms) - 1))
    if D < 2:
        raise ValueError("maxdeg >= 2")
    nv = int(res.n)
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    kept = getattr(res, "trimmed", None)
    if trim and kept is not None and kept[3] >= D:
        lo, hi, w = _sorted_edges(kept[0], kept[1], kept[2])
        m = int(res.info.get("edges", len(lo)))
        retrim = kept[3] > D or thr < float(res.threshold)
    else:
        nv, u, v, w = cycles.edge_list(res)
        lo, hi, w = _sorted_edges(u, v, w)
        m = len(lo)
        retrim = trim
    if thr < float(res.threshold):
        sel = w <= thr
        lo, hi, w = np.ascontiguousarray(lo[sel]), np.ascontiguousarray(hi[sel]), np.ascontiguousarray(w[sel])
    if retrim and len(lo):
        keep = _trim2(res, nv, lo, hi, w, threads, p=D)
        lo, hi, w = np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]), np.ascontiguousarray(w[keep])
    guide = None
    if thr >= float(res.threshold) and len(res.dgms) > D:
        guide = {N: np.asarray(res.dgms[N], float) for N in range(1, D + 1)}
    cr = cup_length_persistence((lo, hi, w), nv, maxdeg=D, kmax=kmax, threshold=thr, min_persistence=min_persistence,
                                guide=guide, budget=budget)
    vals = np.unique(np.concatenate([B.ravel() for d in cr.images.values() for B in d.values()] + [np.zeros(0)]))
    vals = vals[np.isfinite(vals)]
    grid = np.unique(np.r_[0.0, vals, thr])
    C = np.array([[cr.cup_length(a, b) if a <= b else 0 for b in grid] for a in grid], dtype=np.int64) \
        if len(grid) <= 400 else None
    return {
        "images": cr.images, "max": cr.max_cup_length(), "cup_length": cr.cup_length,
        "grid": grid if C is not None else None, "cl": C,
        "edges": int(m), "kept": int(len(lo)), "simplices": cr.simplices, "t": time.perf_counter() - t0,
    }
