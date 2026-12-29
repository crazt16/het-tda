"""정수 계수 호몰로지의 비틀림(torsion), 모든 소수와 지수를 한 번에.

체 하나로 계산한 바코드는 Z와 Z/2를 가리지 못합니다. 여기서는 필트레이션을 정수 위에서 한 번 훑어, 스케일마다
H_k(K_t; Z)의 비틀림 부분군을 Z/4 + Z/9 처럼 지수까지 구합니다 (het/ztor.cpp).
  * 살아 있는 류들의 좌표로 적은 정수 벡터를 단체마다 들고 다닙니다. 새 (k+1)-단체의 류가 0이면 아무 일도 없고,
    맨 앞 계수가 +-1이면 그 좌표를 소거하고, 아니면 그 관계식을 '핵'에 둡니다.
  * 핵이 비어 있으면 그때까지 어떤 H_k(K_t, K_s; Z)에도 비틀림이 없습니다: 모든 소수에 대한 증명입니다.
    모든 차수에서 끝까지 비어 있으면 바코드는 어떤 체로 계산해도 같습니다.
  * 핵의 스미스 표준형이 그 스케일의 비틀림입니다.
  * 비틀림의 생성원을 다음 스케일로 끌고 가면 군 사이의 사상이 나오고, 그것으로 류를 스케일 사이로 잇습니다 (hettda/zlink.py).
수가 int64를 넘으면 크기 제한이 없는 정수로 바꿔 계산합니다.

계산은 HET로 다듬은 필트레이션에서 합니다. 정수에서도 맞는 인증서만 쓰는 다듬기라(het_set_integral) 정수 호몰로지가
그대로입니다.
"""
import ctypes
import time

import numpy as np

import hetpy

from . import cycles
from .cup import _sorted_edges, _trim2
from .zlink import coprime_base, link, powers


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


def class_name(steps):
    """[(9, 0.2, 0.3), (3, 0.3, 0.5)] -> 'Z/9 → Z/3'"""
    return " → ".join(f"Z/{q}" for q, _, _ in steps)


def _run(n, u, v, w, p, max_simplices, budget):
    lib = cycles._load()
    lib.het_ztor.restype = ctypes.c_void_p
    lib.het_ztor_free.argtypes = [ctypes.c_void_p]
    I, D = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
    ptr = lib.het_ztor(int(n), int(len(u)), u.ctypes.data_as(I), v.ctypes.data_as(I), w.ctypes.data_as(D), int(p),
                       ctypes.c_longlong(int(max_simplices)), ctypes.c_longlong(int(budget)))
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


def torsion(res, maxdim=None, threshold=None, threads=0, trim=True, max_simplices=20_000_000, budget=6_000_000_000):
    """res (hettda.Result) -> dict
      'intervals' : {k: [(t0, t1, [q, ...]), ...]}  t0 <= t < t1 인 스케일에서 H_k(K_t; Z)의 비틀림이 Z/q들의 직합
                    (q는 소수 거듭제곱). 비틀림이 없는 구간은 빠집니다. t1 = inf: 스케일 상한까지
      'classes'   : {k: [(t0, t1, [(q, a, b), ...]), ...]}  비틀림 류 하나하나: t0에 나타나 t1에 사라지고, a <= t < b 에서
                    위수가 q. 예: (0.2, 0.5, [(9, 0.2, 0.3), (3, 0.3, 0.5)]) 는 Z/9로 태어나 0.3부터 Z/3.
                    한 스케일에서 살아 있는 류들의 위수를 모으면 그 스케일의 'intervals'와 같습니다. 긴 것부터.
                    류가 다른 류의 p배가 되면 (Z/3이 더 큰 Z/9 안으로 들어가면) 거기서 끝난 것으로 칩니다
      'relative'  : {k: [(t0, t1), ...]}  어떤 s <= t 에 대해 H_k(K_t, K_s; Z)에 비틀림이 있는 구간. 비틀림이 군에는 없고
                    사상에만 있는 곳(생성원이 2배로 가는 곳 등)도 들어갑니다. 값이 같은 단체가 있으면 넉넉하게 잡힐 수 있습니다.
                    None: 수가 너무 커져서 이 부분은 구하지 못함
      'free'      : True면 끝까지 비틀림도 상대 비틀림도 없음: H_1..H_maxdim 바코드가 모든 체에서 같다는 증명
      'reached'   : 여기까지 계산했습니다 (inf: 끝까지). 큰 수의 계산량이 budget을 넘으면 거기서 멈춥니다
      'maxdim', 'edges', 'kept', 'simplices', 't'
    maxdim: H_1..H_maxdim (기본: res의 최고 차수, 최소 1).
    budget: 큰 수(int64를 넘는 수)에 쓸 계산량. 기본값은 1분쯤이고, 보통의 데이터에서는 쓰이지 않습니다."""
    t0 = time.perf_counter()
    p = max(1, len(res.dgms) - 1) if maxdim is None else int(maxdim)
    if not 1 <= p <= 6:
        raise ValueError("비틀림의 최고 차수는 1에서 6 사이여야 합니다.")
    thr = float(res.threshold) if threshold is None else min(float(threshold), float(res.threshold))
    nv, u, v, w = cycles.edge_list(res)
    lo, hi, w = _sorted_edges(u, v, w)
    m = len(lo)
    if thr < float(res.threshold):
        s = w <= thr
        lo, hi, w = np.ascontiguousarray(lo[s]), np.ascontiguousarray(hi[s]), np.ascontiguousarray(w[s])
    if trim and len(lo):
        lib = hetpy.load()
        lib.het_set_integral(1)
        try:
            keep = _trim2(res, nv, lo, hi, w, threads, p=p)
        finally:
            lib.het_set_integral(0)
        lo, hi, w = np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]), np.ascontiguousarray(w[keep])
    o = np.argsort(w, kind="stable")   # ztor는 값 순서의 변을 받습니다
    lo, hi, w = np.ascontiguousarray(lo[o]), np.ascontiguousarray(hi[o]), np.ascontiguousarray(w[o])
    mode, reached, simplices, ev = _run(nv, lo, hi, w, p, max_simplices, budget)
    if mode == 3:
        raise ValueError(f"다듬은 뒤에도 단체가 {max_simplices:,}개를 넘어 멈췄습니다. 최고 차수나 스케일 상한을 낮추거나 표본을 줄여 보세요.")
    if mode == 4:
        raise MemoryError
    end = reached if mode == 2 else np.inf
    intervals, relative, classes = {}, {}, {}
    for k in range(1, p + 1):
        E = [e for e in ev if e[0] == k]
        cl, base = link([(t, ds, M) for _, t, _, ds, M in E], end)
        classes[k] = sorted(((t0_, e[0], [(q ** (j + 1), e[j + 1] if j + 1 < len(e) else t0_, e[j]) for j in range(len(e) - 1, -1, -1)
                                          if j + 1 == len(e) or e[j + 1] < e[j]]) for q, t0_, e in cl),
                            key=lambda c: (-(min(c[1], thr) - c[0]), c[0], c[2]))
        iv, rel = [], []
        for i, (_, t, core, ds, _) in enumerate(E):
            t1 = E[i + 1][1] if i + 1 < len(E) else end
            qs = sorted(q for d in ds for q in powers(d, base))
            if qs:
                if iv and iv[-1][1] == t and iv[-1][2] == qs:
                    iv[-1] = (iv[-1][0], t1, qs)
                else:
                    iv.append((t, t1, qs))
            if core:
                if rel and rel[-1][1] == t:
                    rel[-1] = (rel[-1][0], t1)
                else:
                    rel.append((t, t1))
        intervals[k], relative[k] = iv, rel
    return {"intervals": intervals, "classes": classes, "relative": relative if mode == 0 else None,
            "free": mode == 0 and not any(relative.values()), "reached": float(end), "maxdim": p,
            "edges": int(m), "kept": int(len(lo)), "simplices": simplices, "t": time.perf_counter() - t0}
