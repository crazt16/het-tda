"""Native optional graph search. The high-level API falls back to the Python search."""

import ctypes as C
from functools import lru_cache
from .graph import Cut, no_cut, check_degree


class Verdict(C.Structure):
    _fields_ = [
        ("radius", C.c_double),
        ("kind", C.c_int),
        ("size", C.c_int),
        ("anchors", C.c_int * 64),
        ("probes", C.c_int),
    ]


@lru_cache(maxsize=1)
def _library():
    from ..cycles import _load

    lib = _load()
    if not hasattr(lib, "het_stop"):
        return None
    i = C.c_int
    lib.het_stop.argtypes = [
        i,
        i,
        C.POINTER(i),
        C.POINTER(i),
        C.POINTER(C.c_double),
        i,
        i,
        i,
        C.POINTER(Verdict),
    ]
    lib.het_stop.restype = i
    return lib


def quick(g, k, dense_limit=2048, effort=4):
    check_degree(k)
    if type(dense_limit) != int or dense_limit < 0 or type(effort) != int or effort <= 0:
        raise ValueError("invalid graph search budget")
    if g.n < 2:
        return g.cone(k)
    lib = _library()
    if lib is None or k > 6 or g.n > dense_limit or dense_limit > 8192 or effort > 64:
        return g.universal(k, dense_limit=dense_limit, effort=effort)
    v = Verdict()
    I = C.POINTER(C.c_int)
    r = lib.het_stop(
        g.n,
        len(g.w),
        g.u.ctypes.data_as(I),
        g.v.ctypes.data_as(I),
        g.w.ctypes.data_as(C.POINTER(C.c_double)),
        k,
        dense_limit,
        effort,
        C.byref(v),
    )
    if r:
        raise ArithmeticError("native graph certificate search failed")
    if v.kind == 0:
        return no_cut(g.n, k, "no fast witness", probes=v.probes)
    if v.kind not in (1, 2, 3) or not 0 <= v.size <= 64:
        raise ArithmeticError("unexpected native witness")
    detail = dict(probes=v.probes, native=True)
    method = {1: "cone", 2: "degree", 3: "stars"}[v.kind]
    if v.kind in (1, 3):
        A = v.anchors[: v.size]
        detail.update(anchors=A, miss=(len(A) - 1) // (k + 1))
    return Cut(v.radius, method, k, g.n, detail, method == "cone")
