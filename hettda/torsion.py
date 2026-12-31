"""정수 계수 호몰로지의 비틀림(torsion), 모든 소수와 지수를 한 번에.

체 하나로 계산한 바코드는 Z와 Z/2를 가리지 못합니다. 여기서는 필트레이션을 정수 위에서 한 번 훑어, 스케일마다
H_k(K_t; Z)의 비틀림 부분군을 Z/4 + Z/9 처럼 지수까지 구합니다 (het/ztor.cpp).
  * 살아 있는 류들의 좌표로 적은 정수 벡터를 단체마다 들고 다닙니다. 새 (k+1)-단체의 류가 0이면 아무 일도 없고,
    맨 앞 계수가 +-1이면 그 좌표를 소거하고, 아니면 그 관계식을 '핵'에 둡니다.
  * 핵의 스미스 표준형이 그 스케일의 비틀림입니다.
  * s보다 어린 좌표만 남기고 보면 핵은 H_k(K_t, K_s; Z)의 비틀림을 줍니다. 그것이 모든 s, t, 차수에서 없으면 바코드는
    어떤 체로 계산해도 같습니다: 모든 소수에 대한 증명입니다.
  * 비틀림의 생성원을 다음 스케일로 끌고 가면 군 사이의 사상이 나오고, 그것으로 류를 스케일 사이로 잇습니다 (hettda/zlink.py).
수가 int64를 넘으면 크기 제한이 없는 정수로 바꿔 계산합니다.

계산은 HET로 다듬은 필트레이션에서 합니다. 정수에서도 맞는 인증서만 쓰는 다듬기라(het_set_integral) 정수 호몰로지가
그대로입니다.
"""
import ctypes
import time
from threading import Lock

import numpy as np

import hetpy

from . import cycles
from .cup import _trim2
from .zlink import coprime_base, link, powers
from .stopping.adapter import plan_edges

_integral_lock = Lock()


def prime_powers(d):
    """d -> 소수 거듭제곱의 목록 (12 -> [4, 3]). 소인수분해가 안 되는 큰 수는 그대로 둡니다."""
    return powers(d, coprime_base([d]))


def group_name(qs):
    """[2, 2, 9] -> 'Z/2² ⊕ Z/9'"""
    if not qs:
        return "0"
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    names = []
    for q in sorted(set(qs)):
        m = qs.count(q)
        names.append(f"Z/{q}" if m == 1 else f"(Z/{q}){str(m).translate(sup)}")
    return " ⊕ ".join(names)


def class_name(steps, into=None):
    """[(9, 0.2, 0.3), (3, 0.3, 0.5)] -> 'Z/9 → Z/3',  into = (0.6, 3, 9) 이면 뒤에 '→ Z/9의 3배'"""
    s = " → ".join(f"Z/{q}" for q, _, _ in steps)
    return s if into is None else s + (" → 다른 류의 배수" if into[1] is None else f" → Z/{into[2]}의 {into[1]}배")


def _run(n, u, v, w, p, max_simplices, budget=0, hard=0):
    lib = cycles._load()
    lib.het_ztor.restype = ctypes.c_void_p
    lib.het_ztor_free.argtypes = [ctypes.c_void_p]
    I, D = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
    ptr = lib.het_ztor(int(n), int(len(u)), u.ctypes.data_as(I), v.ctypes.data_as(I), w.ctypes.data_as(D), int(p),
                       ctypes.c_longlong(int(max_simplices)), ctypes.c_longlong(int(budget)), ctypes.c_longlong(int(hard)))
    if not ptr:
        raise MemoryError
    try:
        text = ctypes.string_at(ptr).decode("ascii")
    finally:
        lib.het_ztor_free(ptr)
    lines = [ln.split() for ln in text.splitlines()]
    _, mode, reached, simplices = lines[0]
    ev, last = [], {}
    for ln in lines[1:]:
        k, r = int(ln[1]), int(ln[4])
        x = [int(z) for z in ln[5:]]
        c = last.get(k, 0)
        ev.append((k, float(ln[2]), int(ln[3]), x[:r], [x[r + i * c:r + (i + 1) * c] for i in range(r)]))
        last[k] = r
    return int(mode), float(reached), int(simplices), ev


def _filtered_edges(res, p, threshold, threads, trim, method, coefficients):
    """Always certify on the untrimmed graph, then trim only the strict prefix."""
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    if not np.isfinite(thr) or thr < 0:
        raise ValueError("스케일 상한은 유한한 음이 아닌 값이어야 합니다.")
    if res.n >= 2**21:
        raise ValueError("현재 정수·유리수 엔진은 꼭짓점 수가 2²¹ 미만이어야 합니다.")
    nv, u, v, w = cycles.edge_list(res)
    if len(w) >= 2**31:
        raise ValueError("정수·유리수 엔진의 간선 수 한도를 넘었습니다.")
    if thr < float(res.threshold):
        mask = w <= thr
        u, v, w = u[mask], v[mask], w[mask]
    g, cut, meta = plan_edges(nv, u, v, w, p, method, coefficients)
    _, e = g.prefix(cut.radius)
    lo, hi, w = e["u"], e["v"], e["w"]
    if trim and len(lo):
        # The native integral switch applies to all trimming workers.
        with _integral_lock:
            lib = hetpy.load()
            lib.het_set_integral(1)
            try:
                keep = _trim2(res, nv, lo, hi, w, threads, p=p)
            finally:
                lib.het_set_integral(0)
        lo, hi, w = lo[keep], hi[keep], w[keep]
    order = np.argsort(w, kind="stable")
    return nv, lo[order], hi[order], w[order], cut, meta


def torsion(res, maxdim=None, threshold=None, threads=0, trim=True, max_simplices=20_000_000, budget=0,
            exact=False, early_stop=None):
    """res (hettda.Result) -> dict
      'intervals' : {k: [(t0, t1, [q, ...]), ...]}  t0 <= t < t1 인 스케일에서 H_k(K_t; Z)의 비틀림이 Z/q들의 직합
                    (q는 소수 거듭제곱). 비틀림이 없는 구간은 빠집니다. t1 = inf: 스케일 상한까지
      'classes'   : {k: [(t0, t1, [(q, a, b), ...], into), ...]}  비틀림 류 하나하나: t0에 나타나고, a <= t < b 에서 위수가 q인
                    직합 성분입니다. 예: (0.2, 0.5, [(9, 0.2, 0.3), (3, 0.3, 0.5)], None) 은 Z/9로 태어나 0.3부터 Z/3,
                    0.5에 사라짐. 한 스케일에서 살아 있는 류들의 위수를 모으면 그 스케일의 'intervals'와 같습니다. 긴 것부터.
                    into = (t2, m, q): t1에 사라진 것이 아니라 위수 q인 다른 류의 m배가 되었고, 정말 0이 되는 것은 t2.
                    예: (0.2, 0.3, [(3, 0.2, 0.3)], (0.5, 3, 9)) 는 Z/3이 0.3에 Z/9 안으로 들어가 0.5까지 남음.
                    같은 때 난 류가 여럿이라 하나를 가리킬 수 없으면 m, q는 None
      'relative'  : {k: [(t0, t1), ...]}  어떤 s < t 에 대해 H_k(K_t, K_s; Z)에 비틀림이 있는 t. 비틀림이 군에는 없고 사상에만
                    있는 곳(생성원이 2배로 가는 곳 등)도 들어갑니다. 바코드가 계수 체에 따라 달라지는 것은 이것이 있을 때뿐입니다
      'unsure'    : {k: [(t0, t1), ...]}  'relative'에 들어가는지 가리지 못한 곳. 비틀림이 폭발하는 입력에서 드물게 나옵니다
      'free'      : True면 끝까지 비틀림도 상대 비틀림도 없음: H_1..H_maxdim 바코드가 모든 체에서 같다는 증명
      'reached'   : 여기까지 계산했습니다 (inf: 끝까지)
      'steps'     : {k: [(t, [d, ...], M), ...]} 각 시각의 순환군 위수와 이전 시각에서 오는 전이행렬
      'early_stop': 종료 근거, 반경과 종료 전 간선 수. 분할 금지인 같은 시각의 간선 전체를 함께 처리합니다.
      'maxdim', 'edges', 'kept', 'simplices', 't'
    early_stop을 지정하지 않으면 res의 설정을 따릅니다. abm/lew는 유리수 전용입니다.
    maxdim: H_1..H_maxdim (기본: res의 최고 차수, 최소 1).
    budget: 큰 수(int64를 넘는 수)에 쓸 계산량의 한도. 넘으면 'reached'에서 멈춥니다. 0(기본): 한도 없음.
    exact: True면 'unsure'를 남기지 않고 끝까지 가립니다. 무작위 500점이 넘는 거리행렬 같은 데서는 몇 배 오래 걸릴 수 있습니다."""
    t0 = time.perf_counter()
    p = max(1, len(res.dgms) - 1) if maxdim is None else int(maxdim)
    if not 1 <= p <= 6:
        raise ValueError("비틀림의 최고 차수는 1에서 6 사이여야 합니다.")
    if not isinstance(max_simplices, (int, np.integer)) or not 0 <= max_simplices < 2**31:
        raise ValueError("단체 수 한도는 0 이상 2³¹ 미만의 정수여야 합니다.")
    if not isinstance(budget, (int, np.integer)) or not 0 <= budget < 2**63:
        raise ValueError("연산량 한도를 확인하세요.")
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    method = res.params.get("early_stop", "auto") if early_stop is None else early_stop
    nv, lo, hi, w, cut, meta = _filtered_edges(res, p, threshold, threads, trim, method, "Z")
    m = meta["input_edges"]
    mode, reached, simplices, ev = _run(nv, lo, hi, w, p, max_simplices, budget, 0 if exact else 40_000_000)
    if mode == 3:
        raise ValueError(f"다듬은 뒤에도 단체가 {max_simplices:,}개를 넘어 멈췄습니다. 최고 차수나 스케일 상한을 낮추거나 표본을 줄여 보세요.")
    if mode == 4:
        raise MemoryError
    end = reached if mode == 2 else np.inf
    intervals, relative, unsure, classes, steps = {}, {}, {}, {}, {}
    for k in range(1, p + 1):
        E = [e for e in ev if e[0] == k]
        if mode == 0 and cut.found:
            # The absolute group dies at the cut. For s < cut <= t the
            # relative group in degree k is reduced H_(k-1)(K_s).
            rel = int(k > 1 and bool(intervals[k - 1]))
            if (E and E[-1][3]) or rel != (E[-1][2] if E else 0):
                E.append((k, cut.radius, rel, [], []))
        steps[k] = [(t, ds, M) for _, t, _, ds, M in E]
        cl, base = link(steps[k], end)
        out = []
        for q, birth, e, tail in cl:
            # e[j]: 위수가 q^(j+1) 아래로 떨어지는 때. 큰 위수부터
            st = [(q ** (j + 1), e[j + 1] if j + 1 < len(e) else birth, e[j]) for j in range(len(e) - 1, -1, -1) if j + 1 == len(e) or e[j + 1] < e[j]]
            out.append((birth, e[0], st, None if tail is None else (tail[0],) + ((None, None) if tail[2] is None else (q ** tail[1], q ** tail[3]))))
        classes[k] = sorted(out, key=lambda c: (-(min(c[3][0] if c[3] else c[1], thr) - c[0]), c[0], c[2]))
        iv, rel = [], {1: [], 2: []}
        for i, (_, t, r, ds, _) in enumerate(E):
            t1 = E[i + 1][1] if i + 1 < len(E) else end
            qs = sorted(q for d in ds for q in powers(d, base))
            if qs:
                if iv and iv[-1][1] == t and iv[-1][2] == qs:
                    iv[-1] = (iv[-1][0], t1, qs)
                else:
                    iv.append((t, t1, qs))
            if r:
                if rel[r] and rel[r][-1][1] == t:
                    rel[r][-1] = (rel[r][-1][0], t1)
                else:
                    rel[r].append((t, t1))
        intervals[k], relative[k], unsure[k] = iv, rel[1], rel[2]
    return {"steps": steps, "early_stop": meta, "intervals": intervals, "classes": classes, "relative": relative, "unsure": unsure,
            "free": mode == 0 and not any(relative.values()) and not any(unsure.values()), "reached": float(end), "maxdim": p,
            "edges": int(m), "kept": int(len(lo)), "simplices": simplices, "t": time.perf_counter() - t0}
