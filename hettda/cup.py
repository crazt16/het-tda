"""H1 x H1 -> H2 퍼시스턴트 cup product (F2 계수).

호몰로지 바코드는 구멍의 개수만 셉니다. 토러스와 S2 v S1 v S1 은 베티수가 (1, 2, 1)로 같아서 바코드로는 구분이
안 되지만, 토러스에서는 두 고리의 cup product가 면(2차 클래스)을 만들고 S2 v S1 v S1 에서는 모든 곱이 0입니다.
여기서는 그 곱의 상(像)  I_t = im(H1(K_t) x H1(K_t) -> H2(K_t))  을 퍼시스턴스 모듈로 보고 바코드를 구합니다.

계산은 HET로 다듬은 필트레이션(H0..H2 보존)에서 합니다. 다듬기는 변 e를 지울 때 모든 시점에서 e의 링크가
차수 -1..1 에서 축소 호몰로지 0임을 확인하므로, Mayer-Vietoris로 포함 사상 K'_t -> K_t 가 H0..H2 의 동형입니다.
F2 위에서는 코호몰로지 H0..H2 도 동형이고 제한 사상은 환 준동형이라, cup 구조가 그대로 남습니다. 결과는 다듬기
전과 같고(tests에서 대조), 복합체는 수십~수백 배 작습니다.
"""
import time

import numpy as np

import hetpy

from . import cycles
from .cupbar import cup_persistence


def cup_products(res, min_persistence=0.0, trim=True, threads=0):
    """res (hettda.Result) -> dict
      'cup'         : (k, 2) cup 상 모듈의 바코드, 긴 막대 먼저 (죽지 않으면 inf)
      'cup_factors' : cup 막대마다 그 막대를 만드는 두 H1 막대 [(b, d), (b, d)] (같은 막대 둘이면 제곱 a u a)
      'pairs'       : [{'a': (b, d), 'b': (b, d), 'birth', 'death'}] 두 H1 막대의 곱이 0이 아닌 구간 (하나씩 본 것)
      'h1'          : 계산에 쓴 H1 바코드 (res.dgms[1]과 같음)
      'edges', 'kept', 'triangles', 't'
    min_persistence: 이보다 긴 H1 막대끼리만 곱합니다 (0: 전부, 정확한 상).
    trim: HET 다듬기(H0..H2 보존) 뒤에 계산 (결과는 같고 훨씬 빠름)."""
    t0 = time.perf_counter()
    n, u, v, w = cycles.edge_list(res)
    lo, hi = np.minimum(u, v).astype(np.int32), np.maximum(u, v).astype(np.int32)
    o = np.lexsort((hi, lo))
    lo, hi, w = np.ascontiguousarray(lo[o]), np.ascontiguousarray(hi[o]), np.ascontiguousarray(np.asarray(w, float)[o])
    m = len(lo)
    if trim and m:
        keep, _ = hetpy.trim(int(n), lo, hi, w, 2, "cumulative", threads=threads)
        keep = np.asarray(keep, bool)
        lo, hi, w = lo[keep], hi[keep], w[keep]
    cr = cup_persistence(edges=(lo, hi, w), n=int(n), threshold=float(res.threshold), min_persistence=min_persistence)
    bar = lambda i: (float(cr.dgm1[i, 0]), float(cr.dgm1[i, 1]))  # noqa: E731
    return {
        "cup": cr.cup,
        "cup_factors": [[bar(i), bar(j)] for i, j in cr.cup_pairs],
        "pairs": [{"a": bar(p["i"]), "b": bar(p["j"]), "birth": p["birth"], "death": p["death"]} for p in cr.pairs],
        "h1": cr.dgm1,
        "edges": int(m), "kept": int(len(lo)), "triangles": int(cr.F.T),
        "t": time.perf_counter() - t0,
    }
