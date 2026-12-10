"""H1 x H1 -> H2 퍼시스턴트 cup product (F2 계수).

호몰로지 바코드는 구멍의 개수만 셉니다. 토러스와 S2 v S1 v S1 은 베티수가 (1, 2, 1)로 같아서 바코드로는 구분이
안 되지만, 토러스에서는 두 고리의 cup product가 면(2차 클래스)을 만들고 S2 v S1 v S1 에서는 모든 곱이 0입니다.
여기서는 그 곱의 상(像)  I_t = im(H1(K_t) x H1(K_t) -> H2(K_t))  을 퍼시스턴스 모듈로 보고 바코드를 구합니다.

계산은 HET로 다듬은 필트레이션(H0..H2 보존)에서 합니다. 다듬기는 변 e를 지울 때 모든 시점에서 e의 링크가
차수 -1..1 에서 축소 호몰로지 0임을 확인하므로, Mayer-Vietoris로 포함 사상 K'_t -> K_t 가 H0..H2 의 동형입니다.
F2 위에서는 코호몰로지 H0..H2 도 동형이고 제한 사상은 환 준동형이라, cup 구조가 그대로 남습니다. 결과는 다듬기
전과 같고(tests에서 대조), 복합체는 수십~수백 배 작습니다.

곱할 쌍은 HET의 H2 바코드로 미리 고릅니다(cupbar.fast): cup 상은 H2의 부분 모듈이라 그 막대 [b, d)마다 왼쪽 끝이 같고
d 이후까지 사는 H2 막대 [b, d2)가 있습니다(유도 매칭). 그런 H2 막대가 없는 쌍은 곱하지 않고, 탄생 후보도 그 H2 막대의
왼쪽 끝들뿐입니다. H1 막대 수의 제곱으로 늘던 비용이 출력 크기를 따라갑니다.
"""
import time

import numpy as np

import hetpy

from . import cycles
from .cupbar import cup_persistence


def _h2(res, n, lo, hi, w, threads):
    """res의 H2 다이어그램 (maxdim >= 2로 계산했으면 그대로, 아니면 다듬은 변으로 HET에서)."""
    if len(res.dgms) > 2:
        return np.asarray(res.dgms[2], float)
    import hetph
    return np.asarray(hetph.flag_persistence(int(n), lo, hi, w, maxdim=2, threads=threads)[2], float)


def _sorted_edges(u, v, w):
    lo, hi = np.minimum(u, v).astype(np.int32), np.maximum(u, v).astype(np.int32)
    o = np.lexsort((hi, lo))
    return np.ascontiguousarray(lo[o]), np.ascontiguousarray(hi[o]), np.ascontiguousarray(np.asarray(w, float)[o])


def _trim2(res, n, lo, hi, w, threads, p=2):
    """HET 다듬기 (H0..H_p 보존), PH 계산 때처럼 셀과 apex 힌트를 씁니다."""
    import hetph
    cl = hint = None
    if hetph.use_cells(n) and hetpy.has_cells():
        if res.points is not None:
            cl = hetpy.points_cells(np.ascontiguousarray(res.points, float), hetph._cell_size())
        elif hetpy.has_graph_cells():
            cl = hetpy.graph_cells(int(n), lo, hi, w, hetph._cell_size(), threads=threads)
    if res.points is not None and hetph.use_hints():
        hint = hetpy.mid_hints(np.ascontiguousarray(res.points, float), lo, hi, float(res.threshold), threads=threads,
                               maxdim=p)
    keep, _ = hetpy.trim(int(n), lo, hi, w, p, "cumulative", threads=threads, cells=cl, hint=hint)
    return np.asarray(keep, bool)


def cup_products(res, min_persistence=0.0, trim=True, threads=0, method="fast"):
    """res (hettda.Result) -> dict
      'cup'         : (k, 2) cup 상 모듈의 바코드, 긴 막대 먼저 (죽지 않으면 inf)
      'cup_factors' : cup 막대마다 그 막대를 만드는 두 H1 막대 [(b, d), (b, d)] (같은 막대 둘이면 제곱 a u a)
      'pairs'       : [{'a': (b, d), 'b': (b, d), 'birth', 'death'}] 두 H1 막대의 곱이 0이 아닌 구간 (하나씩 본 것)
      'h1'          : 계산에 쓴 H1 바코드 (res.dgms[1]과 같음)
      'edges', 'kept', 'triangles', 'pairs_formed', 'method', 't'
    min_persistence: 이보다 긴 H1 막대끼리만 곱합니다 (0: 전부, 정확한 상).
    trim: HET 다듬기(H0..H2 보존) 뒤에 계산 (결과는 같고 훨씬 빠름). analyze(..., maxdim>=2, keep_edges=True)로 만든
          res면 그때 다듬은 변을 다시 쓰므로 다듬기를 한 번 더 하지 않습니다.
    method: 'fast' (H2 바코드로 쌍을 고름) | 'reference' (겹치는 쌍 전부; 대조용). 결과는 같습니다."""
    t0 = time.perf_counter()
    n = int(res.n)
    kept = getattr(res, "trimmed", None)
    if trim and kept is not None and kept[3] >= 2:
        # PH를 maxdim >= 2, keep_edges=True로 계산했으면 그때 다듬은 변(H0..H_p 보존, p >= 2)을 그대로 씁니다
        lo, hi, w = _sorted_edges(kept[0], kept[1], kept[2])
        m = int(res.info.get("edges", len(lo)))
    else:
        n, u, v, w = cycles.edge_list(res)
        lo, hi, w = _sorted_edges(u, v, w)
        m = len(lo)
        if trim and m:
            keep = _trim2(res, n, lo, hi, w, threads)
            lo, hi, w = np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]), np.ascontiguousarray(w[keep])
    h2 = _h2(res, n, lo, hi, w, threads) if method == "fast" else None
    cr = cup_persistence(edges=(lo, hi, w), n=int(n), threshold=float(res.threshold), min_persistence=min_persistence,
                         method=method, h2=h2)
    bar = lambda i: (float(cr.dgm1[i, 0]), float(cr.dgm1[i, 1]))  # noqa: E731
    return {
        "cup": cr.cup,
        "cup_factors": [[bar(i), bar(j)] for i, j in cr.cup_pairs],
        "pairs": [{"a": bar(p["i"]), "b": bar(p["j"]), "birth": p["birth"], "death": p["death"]} for p in cr.pairs],
        "h1": cr.dgm1,
        "edges": int(m), "kept": int(len(lo)), "triangles": int(cr.F.T),
        "pairs_formed": cr.candidates, "method": cr.method,
        "t": time.perf_counter() - t0,
    }
