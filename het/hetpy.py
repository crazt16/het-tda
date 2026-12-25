"""ctypes wrapper around libhet.so + helpers for building VR edge lists."""
import ctypes
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_lib = None
_has2 = False
_hasph = False

_I = ctypes.POINTER(ctypes.c_int)
_D = ctypes.POINTER(ctypes.c_double)


def lib_path(stem):
    """The shared library next to this file: stem.so, or on Windows stem.dll (libhet: the AVX2 build libhet_v3.dll
    when the CPU has AVX2, else libhet_v2.dll)."""
    if os.name != "nt":
        return os.path.join(_here, stem + ".so")
    if stem == "libhet":
        avx2 = False
        try:
            avx2 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        except Exception:  # noqa: BLE001
            pass
        for nm in (["libhet_v3.dll"] if avx2 else []) + ["libhet_v2.dll", "libhet.dll"]:
            if os.path.exists(os.path.join(_here, nm)):
                return os.path.join(_here, nm)
    return os.path.join(_here, stem + ".dll")


def load(path=None):
    global _lib, _has2, _hasph
    if _lib is None:
        _lib = ctypes.CDLL(path or os.environ.get("HETLIB") or lib_path("libhet"))
        _lib.het_trim.restype = ctypes.c_int
        _lib.het_trim.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I,
                                  ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong)]
        if hasattr(_lib, "het_trim2"):
            _has2 = True
            _lib.het_trim2.restype = ctypes.c_int
            _lib.het_trim2.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong)]
            if hasattr(_lib, "het_trim3"):  # v39: fixed edges
                _lib.het_trim3.restype = ctypes.c_int
                _lib.het_trim3.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong),
                                           ctypes.POINTER(ctypes.c_uint8)]
            if hasattr(_lib, "het_trim_cells"):  # v39: cell by cell
                _lib.het_trim_cells.restype = ctypes.c_int
                _lib.het_trim_cells.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I, ctypes.c_int,
                                                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong), _I,
                                                ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                                ctypes.POINTER(ctypes.c_longlong)]
            if hasattr(_lib, "het_trim4"):  # v42: apex hints
                _lib.het_trim4.restype = ctypes.c_int
                _lib.het_trim4.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong),
                                           ctypes.POINTER(ctypes.c_uint8), _I]
                _lib.het_trim_cells2.restype = ctypes.c_int
                _lib.het_trim_cells2.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, _I, ctypes.c_int,
                                                 ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_longlong), _I,
                                                 ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                                 ctypes.POINTER(ctypes.c_longlong), _I]
                _lib.het_mid_hints.restype = ctypes.c_longlong
                _lib.het_mid_hints.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_longlong, _I, _I,
                                               ctypes.c_double, ctypes.c_int, _I]
                if hasattr(_lib, "het_geo_hints"):  # (v48: geometric apexes)
                    _lib.het_geo_hints.restype = ctypes.c_longlong
                    _lib.het_geo_hints.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_longlong, _I, _I,
                                                   ctypes.c_double, ctypes.c_int, _I, ctypes.c_int]
                if hasattr(_lib, "het_mid_hints2"):  # (v46: given the top degree)
                    _lib.het_mid_hints2.restype = ctypes.c_longlong
                    _lib.het_mid_hints2.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_longlong, _I, _I,
                                                    ctypes.c_double, ctypes.c_int, _I, ctypes.c_int]
            _lib.het_count_edges.restype = ctypes.c_longlong
            _lib.het_count_edges.argtypes = [ctypes.c_int, _D, ctypes.c_double]
            _lib.het_fill_edges.restype = ctypes.c_longlong
            _lib.het_fill_edges.argtypes = [ctypes.c_int, _D, ctypes.c_double, _I, _I, _D]
        if hasattr(_lib, "het_relabel_edges"):  # v48
            _lib.het_relabel_edges.restype = ctypes.c_int
            _lib.het_relabel_edges.argtypes = [ctypes.c_int, ctypes.c_longlong, _I, _I, _D, _I, _I, _I, _D,
                                               ctypes.POINTER(ctypes.c_longlong)]
        if hasattr(_lib, "het_points_order"):  # v48
            _lib.het_points_order.restype = ctypes.c_int
            _lib.het_points_order.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double, _I]
        if hasattr(_lib, "het_points_order2"):  # v49
            _lib.het_points_order2.restype = ctypes.c_int
            _lib.het_points_order2.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double, ctypes.c_int, _I]
        if hasattr(_lib, "het_trim_points_cells"):  # v48
            _lib.het_trim_points_cells.restype = ctypes.c_longlong
            _lib.het_trim_points_cells.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double, ctypes.c_int, _I,
                                                   ctypes.c_int, ctypes.POINTER(ctypes.c_longlong), _I, ctypes.c_int,
                                                   ctypes.c_double, ctypes.c_double,
                                                   ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
            _lib.het_trim_points_take.restype = ctypes.c_longlong
            _lib.het_trim_points_take.argtypes = [_I, _I, _D]
        if hasattr(_lib, "het_points_sorted_count"):  # v48
            _lib.het_points_sorted_count.restype = ctypes.c_longlong
            _lib.het_points_sorted_count.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double, ctypes.c_int, _I]
            _lib.het_points_sorted_fill.restype = ctypes.c_longlong
            _lib.het_points_sorted_fill.argtypes = [_I, _I, _D]
            if hasattr(_lib, "het_h0_prefix_count"):
                _lib.het_h0_prefix_count.restype = ctypes.c_longlong
                _lib.het_h0_prefix_count.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double,
                                                     ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
        if hasattr(_lib, "het_points_count"):
            _lib.het_points_count.restype = ctypes.c_longlong
            _lib.het_points_count.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_double, ctypes.c_int]
            _lib.het_points_fill.restype = ctypes.c_longlong
            _lib.het_points_fill.argtypes = [_I, _I, _D]
            if hasattr(_lib, "het_graph_cells"):  # v40
                _lib.het_graph_cells.restype = ctypes.c_int
                _lib.het_graph_cells.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, ctypes.c_int,
                                                 ctypes.c_int, _I]
            if hasattr(_lib, "het_points_cells"):  # v39
                _lib.het_points_cells.restype = ctypes.c_int
                _lib.het_points_cells.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_int, _I]
            _lib.het_points_enclosing_radius.restype = ctypes.c_double
            _lib.het_points_enclosing_radius.argtypes = [ctypes.c_int, ctypes.c_int, _D]
        if hasattr(_lib, "het_greedy"):
            _lib.het_greedy.restype = ctypes.c_int
            _lib.het_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_int, ctypes.c_double, _I, _D, _I, _D,
                                        _D]
        if hasattr(_lib, "fph_run"):
            _hasph = True
            _lib.fph_run.restype = ctypes.c_void_p
            _lib.fph_run.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, ctypes.c_int]
            _lib.fph_count.restype = ctypes.c_longlong
            _lib.fph_count.argtypes = [ctypes.c_void_p]
            _lib.fph_fetch.argtypes = [ctypes.c_void_p, _I, _D, _D]
            _lib.fph_free.argtypes = [ctypes.c_void_p]
            if hasattr(_lib, "fph_run2"):
                _lib.fph_run2.restype = ctypes.c_void_p
                _lib.fph_run2.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_double]
                _lib.fph_aborted.restype = ctypes.c_int
                _lib.fph_aborted.argtypes = [ctypes.c_void_p]
            if hasattr(_lib, "fph_run3"):
                _lib.fph_run3.restype = ctypes.c_void_p
                _lib.fph_run3.argtypes = [ctypes.c_int, ctypes.c_int, _I, _I, _D, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_double, ctypes.c_int]
                _lib.fph_switched.restype = ctypes.c_int
                _lib.fph_switched.argtypes = [ctypes.c_void_p]
                _lib.fph_methods.restype = ctypes.c_uint
                _lib.fph_methods.argtypes = [ctypes.c_void_p]
            if hasattr(_lib, "fph_run_condensed"):
                _lib.fph_run_condensed.restype = ctypes.c_void_p
                _lib.fph_run_condensed.argtypes = [ctypes.c_int, _D, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                                   ctypes.c_double, ctypes.c_int]
                _lib.fph_nedges.restype = ctypes.c_longlong
                _lib.fph_nedges.argtypes = [ctypes.c_void_p]
    return _lib


def has_condensed():
    """libhet.so has fph_run_condensed (v26: H_0 / H_1 straight from a condensed distance matrix)."""
    return hasattr(load(), "fph_run_condensed")


def qmask_for(p, mode):
    """mode 'cumulative': preserve H_0..H_p  -> q in {-1..p-1}
       mode 'single'    : preserve H_p only  -> q in {p-2, p-1}"""
    if mode == "cumulative":
        qs = range(-1, p)
    elif mode == "single":
        qs = [p - 2, p - 1]
    else:
        raise ValueError(mode)
    mask = 0
    for q in qs:
        if q < -1 or q > 8:
            raise ValueError("supported local degrees are -1..8")
        mask |= 1 << (q + 1)
    return mask


def edges_below(Dcond, n, thr):
    """(rows, cols, vals) of the condensed distance vector entries <= thr (pdist order)."""
    lib = load()
    D = np.ascontiguousarray(Dcond, dtype=np.float64)
    if not _has2:
        iu = np.triu_indices(n, 1)
        m = D <= thr
        return iu[0][m].astype(np.int32), iu[1][m].astype(np.int32), D[m]
    M = lib.het_count_edges(n, D.ctypes.data_as(_D), float(thr))
    r = np.empty(M, dtype=np.int32)
    c = np.empty(M, dtype=np.int32)
    v = np.empty(M, dtype=np.float64)
    lib.het_fill_edges(n, D.ctypes.data_as(_D), float(thr), r.ctypes.data_as(_I), c.ctypes.data_as(_I),
                       v.ctypes.data_as(_D))
    return r, c, v


def has_points():
    """libhet.so builds edge lists straight from coordinates (v28)."""
    return hasattr(load(), "het_points_count")


def _points(X):
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("points must be an (n, d) array")
    return X


def edges_points(X, thr, threads=0):
    """(rows, cols, vals) of the pairs i < j with |x_i - x_j| <= thr, straight from the coordinates (v28): a grid
    finds the candidate pairs, so no n(n-1)/2 distance matrix is made.  Same list, order and values (bit for bit)
    as edges_below(scipy.spatial.distance.pdist(X), n, thr)."""
    lib = load()
    X = _points(X)
    n, d = X.shape
    M = lib.het_points_count(n, d, X.ctypes.data_as(_D), float(thr), int(threads))
    r = np.empty(M, dtype=np.int32)
    c = np.empty(M, dtype=np.int32)
    v = np.empty(M, dtype=np.float64)
    lib.het_points_fill(r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D))
    return r, c, v


def has_points_sorted():
    """v48: het_points_sorted_count / _fill in the library"""
    return hasattr(load(), "het_points_sorted_count")


def edges_points_sorted(X, thr, threads=0):
    """v48: the edges of a point cloud in a spatial order: (perm, rows, cols, vals), where the edges are those of
    edges_points(X[perm], thr) -- same list, order and values, bit for bit -- with perm[new] = old the points
    renumbered by the Morton key of their cell in a grid of side thr (ties in input order).  The cells' points and
    their coordinates lie together, so the pairs are found without reading coordinates by index (several times faster
    than edges_points on a shuffled cloud), and the rows come out in order.  Persistence diagrams do not depend on the
    numbering.  None when the library lacks it or the coordinates / threshold are not all finite."""
    lib = load()
    if not hasattr(lib, "het_points_sorted_count"):
        return None
    X = _points(X)
    n, d = X.shape
    perm = np.empty(n, dtype=np.int32)
    M = lib.het_points_sorted_count(n, d, X.ctypes.data_as(_D), float(thr), int(threads), perm.ctypes.data_as(_I))
    if M < 0:
        return None
    r = np.empty(M, dtype=np.int32)
    c = np.empty(M, dtype=np.int32)
    v = np.empty(M, dtype=np.float64)
    lib.het_points_sorted_fill(r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D))
    return perm, r, c, v


def _h0_prefix(X, thr, threads):
    """Light point-cloud edges, plus the full count. Only useful if the prefix connects all points."""
    lib = load()
    if not hasattr(lib, "het_h0_prefix_count"):
        return None
    n, d = X.shape
    # This guess only controls how often the full pass is needed.
    radius = thr * (32.0 / n) ** (1.0 / d)
    total = ctypes.c_longlong()
    m = lib.het_h0_prefix_count(n, d, X.ctypes.data_as(_D), thr, radius, threads, ctypes.byref(total))
    if m < 0:
        return None
    r, c = np.empty((2, m), dtype=np.int32)
    v = np.empty(m, dtype=np.float64)
    lib.het_points_sorted_fill(r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D))
    return r, c, v, total.value


def points_order(X, thr, threads=0):
    """v48: the spatial order of edges_points_sorted (perm[new] = old) without making the edges; None when the library
    lacks it or the coordinates / threshold are not all finite.  v49: built on threads (0 = all hardware threads; the
    same order for any count)."""
    lib = load()
    if not hasattr(lib, "het_points_order"):
        return None
    X = _points(X)
    n, d = X.shape
    perm = np.empty(n, dtype=np.int32)
    if hasattr(lib, "het_points_order2"):
        r = lib.het_points_order2(n, d, X.ctypes.data_as(_D), float(thr), int(threads), perm.ctypes.data_as(_I))
    else:
        r = lib.het_points_order(n, d, X.ctypes.data_as(_D), float(thr), perm.ctypes.data_as(_I))
    if r != 0:
        return None
    return perm


def has_trim_points():
    """v48: het_trim_points_cells (the cells' trimming of a point cloud without its edge list) in the library"""
    return hasattr(load(), "het_trim_points_cells")


def trim_points_cells(X, thr, p, cells, mode="cumulative", limits=(0, 0, 0, 0), threads=0, max_halo=None,
                      merge_r=None, cell_info=None, hint_maxdim=None):
    """v48: trim(...) by cells for the edges of a point cloud, without making its edge list: X in the order
    edges_points_sorted gives (X[perm]), thr the threshold (the edges: every pair within it, values as pdist), cells
    one label per point (points_cells(X, size)).  The same decisions as trim(n, *edges_points(X, thr), p, cells=cells)
    without hints; hint_maxdim (the top degree, as mid_hints' maxdim) gives every subproblem the apex hints of its own
    points.  Returns (rows, cols, vals, stats) of the kept edges, in the edge list's order, or None when X is not in
    that order or the library lacks it."""
    lib = load()
    if not hasattr(lib, "het_trim_points_cells"):
        return None
    X = _points(X)
    n, d = X.shape
    cl = np.ascontiguousarray(cells, dtype=np.int32)
    if len(cl) != n:
        raise ValueError("cells: one label per point")
    nc = int(cl.max()) + 1 if n else 0
    stats = np.zeros(9, dtype=np.int64)
    info = np.zeros(14, dtype=np.int64)
    lim = np.ascontiguousarray(limits, dtype=np.int32)
    K = lib.het_trim_points_cells(n, d, X.ctypes.data_as(_D), float(thr), qmask_for(p, mode), lim.ctypes.data_as(_I),
                                  int(threads), stats.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
                                  cl.ctypes.data_as(_I), nc, float(CELL_MAX_HALO if max_halo is None else max_halo),
                                  float(CELL_MERGE_R if merge_r is None else merge_r),
                                  info.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
                                  -1 if hint_maxdim is None else int(hint_maxdim))
    if K < 0:
        return None
    r = np.empty(K, dtype=np.int32)
    c = np.empty(K, dtype=np.int32)
    v = np.empty(K, dtype=np.float64)
    lib.het_trim_points_take(r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D))
    if cell_info is not None:
        cell_info.update(dict(zip(["used", "cells", "colours", "sub_vertices", "sub_edges", "max_vertices",
                                   "max_edges", "halo_est_x1000", "chain", "sub_us", "wall_us", "threads",
                                   "cells_given", "wide"], info.tolist())))
    names = ["processed", "trimmed", "empty_link", "cone", "connected_p1", "exact_pass", "gave_up", "failed", "attach"]
    return r, c, v, dict(zip(names, stats.tolist()))


def enclosing_radius_points(X):
    """min_i max_j |x_i - x_j| for finite coordinates, without the distance matrix (v28; the same value as
    hetph.enclosing_radius(pdist(X), n))."""
    lib = load()
    X = _points(X)
    n, d = X.shape
    return float(lib.het_points_enclosing_radius(n, d, X.ctypes.data_as(_D)))


def greedy(X, m=None, cover=None):
    """Greedy permutation (farthest-point sampling, v29): landmarks until m are chosen or the covering radius is
    <= cover.  The first landmark is the point nearest the centroid; ties go to the smaller index; distances as
    in pdist.  Returns (order, lam, near, dist, r): order = landmark indices in insertion order, lam = their
    insertion radii (lam[0] = inf), near[i] = the landmark nearest to point i (index into X), dist[i] = that
    distance, r = covering radius = max(dist)."""
    lib = load()
    X = _points(X)
    n, d = X.shape
    if m is None and cover is None:
        raise ValueError("give m (number of landmarks) or cover (covering radius)")
    mm = n if m is None else int(m)
    rmin = -1.0 if cover is None else float(cover)
    order = np.empty(max(n, 1), dtype=np.int32)
    lam = np.empty(max(n, 1), dtype=np.float64)
    near = np.empty(max(n, 1), dtype=np.int32)
    dist = np.empty(max(n, 1), dtype=np.float64)
    r = np.zeros(1, dtype=np.float64)
    k = lib.het_greedy(n, d, X.ctypes.data_as(_D), mm, rmin, order.ctypes.data_as(_I), lam.ctypes.data_as(_D),
                       near.ctypes.data_as(_I), dist.ctypes.data_as(_D), r.ctypes.data_as(_D))
    return order[:k].copy(), lam[:k].copy(), near[:n].copy(), dist[:n].copy(), float(r[0])


CELL_SIZE = 8192        # v39: points per cell (points_cells)
CELL_MAX_HALO = 2.6     # v39: the one pass when the cells' vertices with their neighbours exceed this times n
CELL_MERGE_R = 32.0     # v39: cells with fewer than this times their mean degree points are merged


def has_cells():
    """v39: het_trim_cells and het_points_cells in the library"""
    lib = load()
    return hasattr(lib, "het_trim_cells") and hasattr(lib, "het_points_cells")


def has_hints():
    """v42: apex hints (het_trim4, het_trim_cells2, het_mid_hints) in the library"""
    lib = load()
    return hasattr(lib, "het_trim4") and hasattr(lib, "het_mid_hints")


def mid_hints(X, rows, cols, thr, threads=0, maxdim=None):
    """v42: for every edge of a point cloud X (2 or 3 coordinates), the point nearest the middle of its ends among
    the cells around it (het_mid_hints), the first apex candidate of its certificate; -1 for edges in sparse rows
    (their first end's degree, counted on the edges, below HET_HINT_DEG, default 200) and where no point is near.
    v46: given maxdim (the top degree asked for; het_mid_hints2), every row got hints when maxdim >= 2 and there were
    2^21 edges or more; v47: rows of degree 96 or more get hints when maxdim >= 2, at any size (200 below).
    None when no edge got a hint (no dense row, or the dense rows hold less than 5% of the edges), when the library
    has no hints, or when X has another number of coordinates.  The hints do not depend on the thread count."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if not has_hints() or X.ndim != 2 or X.shape[1] not in (2, 3):
        return None
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    cols = np.ascontiguousarray(cols, dtype=np.int32)
    M = len(rows)
    h = np.empty(M, dtype=np.int32)
    if M == 0:
        return h
    lib = load()
    if maxdim is not None and hasattr(lib, "het_mid_hints2"):
        made = lib.het_mid_hints2(X.shape[0], X.shape[1], X.ctypes.data_as(_D), M, rows.ctypes.data_as(_I),
                                  cols.ctypes.data_as(_I), float(thr), int(threads), h.ctypes.data_as(_I), int(maxdim))
    else:
        made = lib.het_mid_hints(X.shape[0], X.shape[1], X.ctypes.data_as(_D), M, rows.ctypes.data_as(_I),
                                 cols.ctypes.data_as(_I), float(thr), int(threads), h.ctypes.data_as(_I))
    return h if made > 0 else None


GEO = 1 << 30           # v48: a hint with this bit set is a geometric apex (geo_hints)


def has_geo():
    """v48: geometric apexes (het_geo_hints) in the library"""
    return hasattr(load(), "het_geo_hints")


def geo_hints(X, rows, cols, thr, threads=0, maxdim=2):
    """v48: for every edge of a point cloud X (2 or 3 coordinates) given by edges_points(X, thr) (every pair within the
    threshold, Euclidean values), the point among the cells around the middle of its ends with the largest margin
    inside its spindle (the points closer than its length s to its whole lens, see het.cpp het_geo_hints), with the
    bit GEO set when that point passes the test in double precision: the edge's link at time s is then a cone on it,
    and the trimming takes it without reading a row.  Else the point alone (an ordinary hint), or -1.  The bit is valid
    only for that edge list (pass the same X, rows and cols to trim).  None when the library has no geometric apexes,
    when X has another number of coordinates, or when maxdim < 2 (the bit serves the certificates of H1 and up's
    cones).  The hints do not depend on the thread count."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if not has_geo() or X.ndim != 2 or X.shape[1] not in (2, 3) or maxdim is None or maxdim < 2:
        return None
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    cols = np.ascontiguousarray(cols, dtype=np.int32)
    M = len(rows)
    h = np.empty(M, dtype=np.int32)
    if M == 0:
        return h
    lib = load()
    made = lib.het_geo_hints(X.shape[0], X.shape[1], X.ctypes.data_as(_D), M, rows.ctypes.data_as(_I),
                             cols.ctypes.data_as(_I), float(thr), int(threads), h.ctypes.data_as(_I), int(maxdim))
    return h if made > 0 else None


CELL_GRAPH_K = 8        # v40: graph_cells' skeleton: every vertex's K shortest edges


def graph_cells(n, rows, cols, vals, size=CELL_SIZE, k=CELL_GRAPH_K, threads=0):
    """v40: compact cells of at most `size` vertices from the weighted graph alone (no coordinates): halving by
    breadth-first order on the skeleton of every vertex's k shortest edges, numbered depth first."""
    lib = load()
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    cols = np.ascontiguousarray(cols, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    cell = np.empty(max(n, 1), dtype=np.int32)
    lib.het_graph_cells(int(n), len(rows), rows.ctypes.data_as(_I), cols.ctypes.data_as(_I), vals.ctypes.data_as(_D),
                        int(size), int(k), int(threads), cell.ctypes.data_as(_I))
    return cell[:n].copy()


def relabel_edges(n, rows, cols, vals, perm):
    """v48: the edge list renumbered by perm (perm[new] = old), written lower end first in the order of an edge list
    (rows, then columns, increasing), values moved along: (rows, cols, vals, order) with order[k] the input index of
    edge k.  None when the library lacks it."""
    lib = load()
    if not hasattr(lib, "het_relabel_edges"):
        return None
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    cols = np.ascontiguousarray(cols, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    perm = np.asarray(perm)
    inv = np.empty(n, dtype=np.int32)
    inv[perm] = np.arange(n, dtype=np.int32)
    M = len(rows)
    r = np.empty(M, dtype=np.int32)
    c = np.empty(M, dtype=np.int32)
    v = np.empty(M, dtype=np.float64)
    o = np.empty(M, dtype=np.int64)
    if lib.het_relabel_edges(int(n), M, rows.ctypes.data_as(_I), cols.ctypes.data_as(_I), vals.ctypes.data_as(_D),
                             inv.ctypes.data_as(_I), r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D),
                             o.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong))) != 0:
        raise ValueError("edges: vertices in 0..n-1")
    return r, c, v, o


def has_graph_cells():
    """v40: het_graph_cells in the library"""
    return hasattr(load(), "het_graph_cells")


def points_cells(X, size=CELL_SIZE):
    """v39: compact cells of at most `size` points (median splits of the widest coordinate, numbered depth first)."""
    lib = load()
    X = _points(X)
    n, d = X.shape
    cell = np.empty(max(n, 1), dtype=np.int32)
    lib.het_points_cells(n, d, X.ctypes.data_as(_D), int(size), cell.ctypes.data_as(_I))
    return cell[:n].copy()


def trim(n, rows, cols, vals, p, mode="single", limits=(0, 0, 0, 0), threads=0, fixed=None, cells=None,
         max_halo=CELL_MAX_HALO, merge_r=CELL_MERGE_R, cell_info=None, hint=None):
    """threads: 0 = automatic (default), 1 = sequential, -k = exactly k threads even for tiny inputs.
    The decisions do not depend on the thread count (v44: in every mode; v36-v43's walker segments could decide a
    rare edge otherwise, so the hybrid's result could follow its clock).
    fixed (v39): optional boolean mask; those edges are kept without a certificate (they stay in every link).
    cells (v39): optional cell label per vertex (e.g. points_cells(X)): trim cell by cell (het_trim_cells; the one pass
    when the cells' vertices with their neighbours exceed max_halo times n).  The decisions then depend on the cells
    (and still not on the threads); PH is preserved either way.  cell_info: a dict to fill with the cells' figures.
    merge_r: cells with fewer than merge_r x their mean degree points are merged first; v45: then a cell into its
    denser neighbour while that neighbour's links are flooded by it over t times the merged cell's work (environment
    variable HET_CELL_FLOOD=t; v46: 6 by default, 0: off), v46: only if the merged cell's mean degree is at least
    HET_CELL_CONTRAST (1.25; 0: no gate) times its neighbours' (weighted by the edges between them); merge_r <= 0: no
    merging at all.  One cell with more than half of the edges after merging means the one pass (HET_CELLS_BIG sets
    the share; 1: never), v46: below 2^19 points only (HET_CELLS_BIG_N; v47: 2^18); a cell with a quarter of the edge
    ends or more reads its subproblem from the edges themselves (HET_CELL_SCAN sets the share).  v47: the flood merges
    are undone when they lengthen the cells' simulated schedule over 1.10 times (HET_CELL_SCHED sets the factor; 0: no
    check).
    hint (v42): optional vertex label per edge (-1: none), the first apex candidate of its certificate (mid_hints).
    Any hint is safe (a candidate is used only when it is an apex); the decisions then depend on the hints too."""
    lib = load()
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    cols = np.ascontiguousarray(cols, dtype=np.int32)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    M = len(rows)
    keep = np.zeros(M, dtype=np.uint8)
    stats = np.zeros(9, dtype=np.int64)
    lim = np.ascontiguousarray(limits, dtype=np.int32)
    args = (n, M, rows.ctypes.data_as(_I), cols.ctypes.data_as(_I), vals.ctypes.data_as(_D),
            qmask_for(p, mode), lim.ctypes.data_as(_I))
    out = (keep.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), stats.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    hp = None
    if hint is not None:
        if not has_hints():
            raise RuntimeError("this libhet.so has no apex hints (v42)")
        hint = np.ascontiguousarray(hint, dtype=np.int32)
        if len(hint) != M:
            raise ValueError("hint: one entry per edge")
        hp = hint.ctypes.data_as(_I)
    if cells is not None and fixed is None:
        cl = np.ascontiguousarray(cells, dtype=np.int32)
        if len(cl) != n:
            raise ValueError("cells: one label per vertex")
        nc = int(cl.max()) + 1 if n else 0
        info = np.zeros(14, dtype=np.int64)
        if hp is not None:
            lib.het_trim_cells2(*args, int(threads), *out, cl.ctypes.data_as(_I), nc, float(max_halo), float(merge_r),
                                info.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), hp)
        else:
            lib.het_trim_cells(*args, int(threads), *out, cl.ctypes.data_as(_I), nc, float(max_halo), float(merge_r),
                               info.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
        if cell_info is not None:
            cell_info.update(dict(zip(["used", "cells", "colours", "sub_vertices", "sub_edges", "max_vertices",
                                       "max_edges", "halo_est_x1000", "chain", "sub_us", "wall_us", "threads",
                                       "cells_given", "wide"],
                                      info.tolist())))
    elif fixed is not None or hp is not None:
        fp = None
        if fixed is not None:
            fx = np.ascontiguousarray(fixed, dtype=np.uint8)
            if len(fx) != M:
                raise ValueError("fixed: one entry per edge")
            fp = fx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if hp is not None:
            lib.het_trim4(*args, int(threads), *out, fp, hp)
        else:
            lib.het_trim3(*args, int(threads), *out, fp)
    elif _has2:
        lib.het_trim2(*args, int(threads), *out)
    else:
        lib.het_trim(*args, *out)
    names = ["processed", "trimmed", "empty_link", "cone", "connected_p1", "exact_pass", "gave_up", "failed", "attach"]
    return keep.astype(bool), dict(zip(names, stats.tolist()))


class FillIn(RuntimeError):
    """kept for compatibility: the engine no longer gives up (it switches to forward annotation)."""


_MODES = {"auto": 0, "cohomology": 1, "forward": 2}


def ph(n, rows, cols, vals, maxdim, threads=0, budget=0.0, method="auto", info=None):
    """Persistence diagrams H_0..H_maxdim of the flag filtration of the edge list (all vertices at 0),
    computed by the built-in engine (fph.cpp).  Returns a list of (k, 2) arrays (death inf = essential).
    method: 'auto' (forward annotation for H1 and a top H2, cohomology elsewhere with a switch to forward
    annotation past the fill-in budget), 'cohomology' or 'forward' (one algorithm for every dimension).
    budget: pushes per simplex before a cohomology dimension switches (0 = engine default).
    info: optional dict that receives 'switched' (number of switched dimensions) and 'forward_dims'."""
    lib = load()
    if not _hasph:
        raise RuntimeError("this libhet.so was built without fph.cpp")
    r = np.ascontiguousarray(rows, dtype=np.int32)
    c = np.ascontiguousarray(cols, dtype=np.int32)
    v = np.ascontiguousarray(vals, dtype=np.float64)
    args = (int(n), len(r), r.ctypes.data_as(_I), c.ctypes.data_as(_I), v.ctypes.data_as(_D), int(maxdim),
            int(threads), float(budget))
    if hasattr(lib, "fph_run3"):
        h = lib.fph_run3(*args, _MODES[method])
    else:
        h = lib.fph_run2(*args)
    if not h:
        raise ValueError("fph: n too large for the requested dimension (vertex bits x (maxdim + 2) > 128)")
    if hasattr(lib, "fph_run3") and info is not None:
        m = lib.fph_methods(h)
        info["switched"] = lib.fph_switched(h)
        info["forward_dims"] = [q for q in range(1, int(maxdim) + 1) if (m >> q) & 1]
    elif lib.fph_aborted(h):
        lib.fph_free(h)
        raise FillIn("fph: fill-in budget exceeded")
    return _fetch(lib, h, maxdim)


def _fetch(lib, h, maxdim):
    k = lib.fph_count(h)
    d = np.empty(k, np.int32)
    b = np.empty(k)
    e = np.empty(k)
    lib.fph_fetch(h, d.ctypes.data_as(_I), b.ctypes.data_as(_D), e.ctypes.data_as(_D))
    lib.fph_free(h)
    out = []
    for q in range(maxdim + 1):
        m = d == q
        D = np.c_[b[m], e[m]]
        out.append(D[np.lexsort((D[:, 1], D[:, 0]))] if len(D) else D.reshape(0, 2))
    return out


def ph_condensed(Dcond, n, thr, maxdim, threads=0, budget=0.0, method="auto", info=None):
    """Persistence diagrams H_0..H_maxdim of the flag filtration of the entries <= thr of a condensed distance
    matrix (scipy pdist order), all vertices at 0.  maxdim <= 1: the edges go straight into the engine's
    value buckets (no edge list; v26).  Higher maxdim: the engine builds the edge list itself.
    info: optional dict that receives 'edges'."""
    lib = load()
    if not hasattr(lib, "fph_run_condensed"):
        raise RuntimeError("this libhet.so has no fph_run_condensed")
    D = np.ascontiguousarray(Dcond, dtype=np.float64)
    if len(D) != n * (n - 1) // 2:
        raise ValueError("condensed matrix of the wrong length")
    h = lib.fph_run_condensed(int(n), D.ctypes.data_as(_D), float(thr), int(maxdim), int(threads), float(budget),
                              _MODES[method])
    if not h:
        raise ValueError("fph: n too large for the requested dimension (vertex bits x (maxdim + 2) > 128)")
    if info is not None:
        info["edges"] = int(lib.fph_nedges(h))
    return _fetch(lib, h, maxdim)
