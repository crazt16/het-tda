"""퍼시스턴트 Steenrod square  Sq^k : H^n -> H^(n+k)  (F2 계수).

베티수와 cup product가 같아도 Steenrod square가 다를 수 있습니다. Sq^k는 코호몰로지 사이의 자연스러운 선형 사상이라
그 상(像) I_t = im(Sq^k : H^n(K_t) -> H^(n+k)(K_t)) 이 다시 퍼시스턴스 모듈이고, 그 바코드를 구합니다
(Lupo, Medina-Mardones, Tauzin의 Steenrod 바코드).
  * Sq^n은 제곱 a -> a u a 입니다. Sq^1 : H^1 -> H^2 는 토러스에서 0이고 클라인 병에서 0이 아닙니다(w1 != 0). 둘은 F2
    베티수 (1, 2, 1)이 같고 cup 상도 둘 다 H^2 전체라 바코드와 cup으로는 구분되지 않습니다.
  * Sq^1 : H^2 -> H^3 은 RP^2의 현수 SRP^2 에서 0이 아니고 S^2 v S^3 에서 0입니다(베티수 같음, cup product 모두 0).

코체인 공식은 Medina-Mardones의 cup-i 곱(cupbar.steenrod), 계산은 HET로 다듬은 필트레이션(H0..H_(n+k) 보존)에서
합니다. 다듬기의 포함 사상이 H0..H_(n+k) 동형이고 Sq^k는 자연스러우므로 상 모듈이 그대로입니다.
"""
import time

import numpy as np

from . import cycles
from .cup import _sorted_edges, _trim2
from .cupbar.steenrod import steenrod_persistence


def steenrod_squares(res, k=1, n=1, min_persistence=0.0, trim=True, threads=0, threshold=None, budget=60_000_000):
    """res (hettda.Result) -> dict
      'sq'        : (r, 2) im(Sq^k : H^n -> H^(n+k)) 의 바코드, 긴 막대 먼저 (죽지 않으면 inf)
      'sq_source' : sq 막대마다 그 막대를 만드는 H^n 막대 (b, d)
      'single'    : [{'bar': (b, d), 'birth', 'death'}] H^n 막대 하나의 대표 a에 대해 [Sq^k a] != 0 인 구간
      'hn'        : 계산에 쓴 H^n 바코드 (res.dgms[n]과 같음)
      'edges', 'kept', 'simplices' (차원별 단체 수), 't'
    min_persistence: 이보다 긴 H^n 막대만 생성원으로 씁니다 (0: 전부, 정확한 상).
    trim: HET 다듬기(H0..H_(n+k) 보존) 뒤에 계산 (결과는 같고 훨씬 빠름). analyze(..., maxdim >= n+k, keep_edges=True)로
          만든 res면 그때 다듬은 변에서 시작합니다(더 높은 차수까지 보존하며 다듬은 변이면 한 번 더 다듬음).
    threshold: 이 스케일까지만 계산합니다 (기본: res의 스케일 상한). 그때 살아 있는 막대는 inf로 나옵니다.
    n + k >= 3이면 사면체 이상을 파이썬에서 나열하므로, 단체 후보가 budget을 넘으면 cupbar.flagk.TooLarge를 냅니다:
    threshold를 낮추거나 표본을 줄이세요."""
    t0 = time.perf_counter()
    k, n = int(k), int(n)
    if k < 1 or n < 1:
        raise ValueError("k >= 1, n >= 1")
    N = n + k
    nv = int(res.n)
    kept = getattr(res, "trimmed", None)
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    if trim and kept is not None and kept[3] >= N:
        lo, hi, w = _sorted_edges(kept[0], kept[1], kept[2])
        m = int(res.info.get("edges", len(lo)))
        retrim = kept[3] > N or thr < float(res.threshold)   # trimming for H0..H_N (or a lower cap) removes more
    else:
        nv, u, v, w = cycles.edge_list(res)
        lo, hi, w = _sorted_edges(u, v, w)
        m = len(lo)
        retrim = trim
    if thr < float(res.threshold):
        sel = w <= thr
        lo, hi, w = np.ascontiguousarray(lo[sel]), np.ascontiguousarray(hi[sel]), np.ascontiguousarray(w[sel])
    if retrim and len(lo):
        keep = _trim2(res, nv, lo, hi, w, threads, p=N)
        lo, hi, w = np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]), np.ascontiguousarray(w[keep])
    sr = steenrod_persistence(edges=(lo, hi, w), n_vertices=nv, threshold=thr, k=k, n=n,
                              min_persistence=min_persistence, budget=budget)
    bar = lambda i: (float(sr.hn[i, 0]), float(sr.hn[i, 1]))  # noqa: E731
    return {
        "sq": sr.sq,
        "sq_source": [bar(i) for i in sr.sq_source],
        "single": [{"bar": bar(s["i"]), "birth": s["birth"], "death": s["death"]} for s in (sr.single or [])],
        "hn": sr.hn,
        "edges": int(m), "kept": int(len(lo)), "simplices": sr.simplices,
        "t": time.perf_counter() - t0,
    }
