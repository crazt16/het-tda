"""퍼시스턴트 삼중 Massey 곱 (F2 계수, 1차 클래스 셋).

cup product가 0인 곳에서 다음 층의 정보입니다. a u b = 0, b u c = 0 이면 <a, b, c> 가 H^2 에서 a u H^1 + H^1 u c 만큼의
모호함을 두고 정의됩니다. 보로메오 고리처럼 둘씩은 안 엮였는데 셋이 엮인 구조를 봅니다.
불변량: 스케일 t마다 I_t = cup 상, Q_t = H^2 / I_t, V_t = ker(mu x 1) n ker(1 x mu) (H^1 텐서 셋)일 때 Massey 곱은
선형 사상 m : V_t -> Q_t 로 잘 정의되고(행렬 Massey 곱), 그 상 M_t = m(V_t)는 Q의 퍼시스턴스 부분 모듈입니다. 그 바코드를
구합니다(cupbar.massey). 예: 세 원의 한 점 합에 [[x, y], z] 를 따라 원판을 붙인 2-복합체는 베티수 (1, 3, 1), cup
product 모두 0이지만 Massey 막대가 하나 있습니다. [x, y]를 따라 붙이면 cup 막대가 생기고 Massey 막대는 없습니다.
계산은 HET로 다듬은 필트레이션(H0..H2 보존)에서 합니다: 포함 사상이 H^1, H^2 동형이고 Massey 사상은 자연스러워서
M이 그대로입니다.
"""
import time

import numpy as np

from . import cycles
from .cup import _sorted_edges, _trim2
from .cupbar.massey import massey_persistence


def massey_products(res, min_persistence=0.0, trim=True, threads=0, threshold=None, max_alive=14,
                    budget=60_000_000):
    """res (hettda.Result) -> dict
      'massey' : (s, 2) Massey 상 M 의 바코드 (Q = H^2 / cup 상 안에서), 긴 막대 먼저
      'cup'    : (r, 2) 같은 H^1 막대들이 만드는 cup 상의 바코드,  'h1': 쓴 H^1 막대
      'levels' : Q != 0 이라 계산한 사건 수, 'edges', 'kept', 'simplices', 't'
    min_persistence: 이보다 긴 H^1 막대만 씁니다 (0: 전부, 정확). 한 스케일에서 살아 있는 막대가 max_alive를 넘으면
    텐서 공간이 너무 커서 멈추고 알려 줍니다: 그때 min_persistence를 올리세요."""
    t0 = time.perf_counter()
    nv = int(res.n)
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    kept = getattr(res, "trimmed", None)
    if trim and kept is not None and kept[3] >= 2:
        lo, hi, w = _sorted_edges(kept[0], kept[1], kept[2])
        m = int(res.info.get("edges", len(lo)))
        retrim = kept[3] > 2 or thr < float(res.threshold)
    else:
        nv, u, v, w = cycles.edge_list(res)
        lo, hi, w = _sorted_edges(u, v, w)
        m = len(lo)
        retrim = trim
    if thr < float(res.threshold):
        sel = w <= thr
        lo, hi, w = np.ascontiguousarray(lo[sel]), np.ascontiguousarray(hi[sel]), np.ascontiguousarray(w[sel])
    if retrim and len(lo):
        keep = _trim2(res, nv, lo, hi, w, threads, p=2)
        lo, hi, w = np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]), np.ascontiguousarray(w[keep])
    guide2 = np.asarray(res.dgms[2], float) if (len(res.dgms) > 2 and thr >= float(res.threshold)) else None
    mr = massey_persistence((lo, hi, w), nv, threshold=thr, min_persistence=min_persistence, guide2=guide2,
                            max_alive=max_alive, budget=budget)
    return {"massey": mr.massey, "cup": mr.cup, "h1": mr.h1, "levels": mr.levels,
            "edges": int(m), "kept": int(len(lo)), "simplices": mr.simplices, "t": time.perf_counter() - t0}
