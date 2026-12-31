"""Characteristic-zero persistence with optional ABM / Lew spectral stopping."""

import ctypes
from time import perf_counter
import math

from . import cycles
from .pipeline import prepare_data, Result
from .stopping.adapter import source
from .torsion import _filtered_edges


def _run(n, u, v, w, k, limit):
    lib = cycles._load()
    if not hasattr(lib, "het_rational"):
        raise RuntimeError("libhetcyc가 오래된 버전입니다. 현재 브랜치의 라이브러리로 업데이트하세요.")
    I = ctypes.POINTER(ctypes.c_int)
    D = ctypes.POINTER(ctypes.c_double)
    lib.het_rational.argtypes = [ctypes.c_int, ctypes.c_int, I, I, D, ctypes.c_int, ctypes.c_longlong]
    lib.het_rational.restype = ctypes.c_void_p
    lib.het_ztor_free.argtypes = [ctypes.c_void_p]
    lib.het_ztor_free.restype = None
    ptr = lib.het_rational(n, len(w), u.ctypes.data_as(I), v.ctypes.data_as(I), w.ctypes.data_as(D), k, limit)
    if not ptr:
        raise MemoryError("유리수 계산을 마치지 못했습니다.")
    try:
        lines = ctypes.string_at(ptr).decode("ascii").splitlines()
    finally:
        lib.het_ztor_free(ptr)
    _, mode, count = lines[0].split()
    if mode == "3":
        raise ValueError(f"유리수 계산에서 단체 수가 한도 {limit:,}개를 넘었습니다.")
    if mode != "0":
        raise ArithmeticError("유리수 축약을 마치지 못했습니다. 부분 결과는 반환하지 않습니다.")
    return int(count), lines[1:]


def rational_persistence(
    data, kind=None, *, maxdim=None, early_stop="lew", max_simplices=20_000_000, trim=True, threads=0, **params
):
    """Q barcodes for degrees 1..maxdim, without computing F2 first.

    Accepts the inputs of hettda.analyze, or a Result for its original graph.
    The spectrum proves only a cutoff. Barcodes before it use exact integer
    arithmetic, retrying with arbitrary precision on overflow.
    """
    start = perf_counter()
    if isinstance(data, Result):
        if params or kind is not None:
            raise ValueError("Result를 재사용할 때는 원래 입력과 스케일 상한을 그대로 씁니다.")
        res = data
        if maxdim is None:
            maxdim = max(1, len(res.dgms) - 1)
    else:
        if maxdim is None:
            maxdim = 1
        res = source(prepare_data(data, kind, maxdim=maxdim, threads=threads, **params))
    if type(maxdim) is not int or not 1 <= maxdim <= 6:
        raise ValueError("유리수 계산의 최고 차수는 1에서 6 사이여야 합니다.")
    if type(max_simplices) is not int or not 0 <= max_simplices < 2**31:
        raise ValueError("단체 수 한도는 0 이상 2³¹ 미만의 정수여야 합니다.")
    n, u, v, w, cut, meta = _filtered_edges(res, maxdim, None, threads, trim, early_stop, "Q")
    count, lines = _run(n, u, v, w, maxdim, max_simplices)
    bars = {k: [] for k in range(1, maxdim + 1)}
    for line in lines:
        _, k, birth, death = line.split()
        b, d = float(birth), float(death)
        if math.isinf(d):
            d = cut.radius
        if b < d:
            bars[int(k)].append((b, d))
    for rows in bars.values():
        rows.sort()
    return {
        "bars": bars,
        "early_stop": meta,
        "n": n,
        "threshold": float(res.threshold),
        "maxdim": maxdim,
        "edges": meta["input_edges"],
        "kept": len(w),
        "simplices": count,
        "notes": list(res.notes),
        "t": perf_counter() - start,
    }
