"""hetph: Vietoris-Rips persistent homology with homological edge trimming (HET).

    from hetph import vr_persistence
    dgms = vr_persistence(points, maxdim=3)                   # point cloud
    dgms = vr_persistence(D=dist_matrix, maxdim=2, threshold=0.8)

For maxdim >= 2 the edge set is first trimmed (every deletion certified to preserve
H_0..H_maxdim exactly, see het.cpp), then a standard engine computes the diagrams of the
much smaller filtration.  For maxdim <= 1 trimming does not pay off; since v26 the distances go
straight into the engine (value buckets, no edge list and no full sort; see fph.cpp).

Point clouds (v28): the edges below the threshold come straight from the coordinates (a grid finds the
pairs; no n(n-1)/2 distance matrix), the same edge list and values as scipy's pdist; the default threshold
(enclosing radius) is computed without the matrix as well.

Point clouds (v48): the points are first renumbered by the Morton order of their grid cells (the diagrams do not
depend on the numbering), so the edges come out already sorted, 2.9-4.5x faster than v28's generator, and each
cell's vertices and edges lie together for the trimming.  From 2^19 points the cells are trimmed without the edge
list: every subproblem is built from the coordinates and a finished cell's kept edges are looked up in its hash
table, so no array of the edges' size is made.

Large point clouds (v29): vr_persistence_approx(X, landmarks=m, exact_below=T0) computes the diagrams of a
landmark filtration exactly (trimming + engine): bottleneck distance <= 2r from the exact diagrams of X, r = the
covering radius of the m greedy landmarks (returned in info['bound']); with exact_below=T0 it is the Vietoris-Rips
filtration of X itself below T0, so every bar that dies before T0 is exact.

    dgms = vr_persistence_approx(X, maxdim=2, landmarks=2000)                    # 10^6 points: seconds
    dgms = vr_persistence_approx(X, maxdim=2, landmarks=2000, exact_below=0.14)  # exact below 0.14

Engine: the built-in engine fph.cpp for every maxdim.  Per dimension it uses either cohomology
(bitset cofacets, apparent pairs found locally, 128-bit simplex keys, so no index overflow at high
degrees) or forward annotation (homology order with lazy coordinates and active enumeration, for
low degrees with much homology: dense H1, random distance matrices, noisy data); both give the same
pairs.  engine='redzed' / 'gph' / 'ripser' still hand the (trimmed) filtration to those packages.
"""
import os
import time

import numpy as np

import hetpy

__all__ = ["vr_persistence", "vr_persistence_approx", "enclosing_radius"]


def _condensed(X=None, D=None):
    from scipy.spatial.distance import pdist, squareform
    if D is not None:
        D = np.asarray(D, dtype=np.float64)
        if D.ndim == 2:
            n = D.shape[0]
            return squareform(D, checks=False), n
        n = int(round((1 + np.sqrt(1 + 8 * len(D))) / 2))
        return D, n
    X = np.asarray(X, dtype=np.float64)
    return pdist(X), X.shape[0]


def enclosing_radius(Dcond, n):
    """Smallest r such that some vertex is within r of all others; beyond it the VR complex is a cone."""
    from scipy.spatial.distance import squareform
    return float(np.min(np.max(squareform(Dcond), axis=1)))


def _available(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


_MODULES = {"redzed": "redzed_tda", "gph": "gph", "ripser": "ripser"}


def _engine(name, density, maxdim=2):
    """'auto': the built-in engine (forward annotation covers the dense low-degree cases)."""
    return "fph" if name == "auto" else name


def _run_engine(engine, n, r, c, v, maxdim, thr, threads=0):
    """Persistence of the flag filtration given by the edge list (r, c, v), all vertices at 0."""
    if engine == "fph":
        return hetpy.ph(n, r, c, v, maxdim, threads=threads)
    if engine == "redzed":
        import redzed_tda as rz
        big = 2.0 * thr + 1.0
        D = np.full((n, n), big)
        np.fill_diagonal(D, 0.0)
        D[r, c] = v
        D[c, r] = v
        return [np.asarray(d) for d in rz.rips(D, maxdim=maxdim, threshold=thr)]
    from scipy.sparse import coo_matrix
    lo, hi = np.minimum(r, c), np.maximum(r, c)
    M = coo_matrix((np.r_[v, np.zeros(n)], (np.r_[lo, np.arange(n)], np.r_[hi, np.arange(n)])), shape=(n, n))
    if engine == "gph":
        from gph import ripser_parallel
        return ripser_parallel(M, metric="precomputed", maxdim=maxdim, thresh=thr, n_threads=-1)["dgms"]
    if engine == "ripser":
        from ripser import ripser
        return ripser(M.tocsr(), distance_matrix=True, maxdim=maxdim, thresh=thr)["dgms"]
    if engine == "ref":  # brute force, tiny inputs only (tests)
        from ref import INF, flag_persistence
        W = [[INF] * n for _ in range(n)]
        for a, b, x in zip(r, c, v):
            W[a][b] = W[b][a] = float(x)
        d = flag_persistence(W, maxdim)
        return [np.array(d[k], dtype=float).reshape(-1, 2) for k in range(maxdim + 1)]
    raise ValueError(engine)


FILL_IN_BUDGET = 0.0  # 0: engine default (pushes per simplex before a cohomology dimension switches)


def _fph_or_fallback(n, r, c, v, maxdim, thr, threads):
    """The built-in engine (kept under this name for the benchmark scripts); it no longer needs another
    engine on heavy fill-in: the dimension switches to forward annotation inside fph."""
    return hetpy.ph(n, r, c, v, maxdim, threads=threads, budget=FILL_IN_BUDGET), "fph"


def vr_persistence(X=None, D=None, maxdim=2, threshold=None, engine="auto", trim=None, info=None, threads=0,
                   cells=None):
    """Persistence diagrams H_0..H_maxdim of the Vietoris-Rips filtration (F2 coefficients).

    X: (n, d) points, or D: (n, n) distance matrix / condensed distances.
    threshold: largest scale (default: enclosing radius, which loses no finite bar).
    trim: force (True) or skip (False) homological edge trimming; default: maxdim >= 2.
    info: optional dict that receives timings and edge counts.
    threads: threads for trimming and the built-in engine (0 = automatic, 1 = sequential).
    cells (v39): trim cell by cell (True / False; default: from 3 x hetpy.CELL_SIZE points on; the environment
    variable HET_CELLS=0|1 overrides the default).  The cells come from the coordinates when X is given, and from the
    graph alone for a distance matrix (v40; HET_CELLS_GRAPH=1: from the graph also with coordinates).  The diagrams
    are the same either way; the kept edges differ a little.
    Point clouds (v48): renumbered in a spatial order first (HET_SPATIAL=0: the input order, as before); trimmed by
    cells from 2^19 points on, without an edge list: each cell's subproblem from the coordinates
    (HET_POINTS_CELLS=0|1 turns that off / on whatever the size).
    """
    t0 = time.perf_counter()
    do_trim = (maxdim >= 2) if trim is None else bool(trim)
    P = _finite_points(X) if D is None else None
    if P is not None:
        # v28: points with finite coordinates: the edges straight from the coordinates (a grid finds the pairs
        # within the threshold; no n(n-1)/2 distance matrix, same edge list and values as pdist)
        n = P.shape[0]
        thr = hetpy.enclosing_radius_points(P) if threshold is None else float(threshold)
        # v48: the points renumbered in a spatial order first (the diagrams do not depend on the numbering): the edges
        # come out several times faster, and the cells' vertices and edges lie together for the trimming
        if use_spatial_order():
            # A connected light prefix contains a full minimum spanning tree.
            # Its remaining edges cannot change H0, including with ties or
            # zero distances. Never infer connectivity from the radius guess.
            if (maxdim == 0 and not do_trim and engine in ("auto", "fph")
                    and n >= 512 and 1 <= P.shape[1] <= 4 and 1e-120 < thr < 1e120
                    and not os.environ.get("FPH_NOFILTER")
                    # The web app supplies the radius explicitly. Skip small
                    # cutoffs unlikely to benefit from building a prefix.
                    and (threshold is None or thr >= np.ptp(P, axis=0).max() * 0.5)):
                prefix = hetpy._h0_prefix(P, thr, threads)
                if prefix is not None:
                    r, c, v, total = prefix
                    if len(v) >= n - 1:
                        t1 = time.perf_counter()
                        dgms = hetpy.ph(n, r, c, v, 0, threads=threads)
                        if len(v) == total or np.count_nonzero(np.isinf(dgms[0][:, 1])) == 1:
                            if info is not None:
                                info.update(n=n, threshold=thr, edges=total, kept=total, engine="fph",
                                            trimmed=False, t_edges=t1 - t0, t_trim=0.0,
                                            t_engine=time.perf_counter() - t1, trim_stats={})
                            return dgms
                    del prefix, r, c, v
            if (do_trim and maxdim >= 1 and use_cells(n, cells) and hetpy.has_cells() and use_points_cells(n)
                    and os.environ.get("HET_CELLS_GRAPH", "0") == "0"):
                # v48: large clouds by cells without their edge list (the subproblems from the coordinates)
                perm = hetpy.points_order(P, thr, threads=threads)
                if perm is not None:
                    return _unperm(perm, info,
                                   _points_cells(np.ascontiguousarray(P[perm]), maxdim, thr, engine, info, threads, t0))
            es = hetpy.edges_points_sorted(P, thr, threads=threads)
            if es is not None:
                perm, r, c, v = es
                P = np.ascontiguousarray(P[perm])
                return _unperm(perm, info, _from_edges(n, r, c, v, maxdim, thr, do_trim, engine, info, threads, t0,
                                                       points=P, cells=cells))
        r, c, v = hetpy.edges_points(P, thr, threads=threads)
        return _from_edges(n, r, c, v, maxdim, thr, do_trim, engine, info, threads, t0, points=P, cells=cells)
    Dc, n = _condensed(X, D)
    thr = enclosing_radius(Dc, n) if threshold is None else float(threshold)
    if maxdim <= 1 and not do_trim and engine in ("auto", "fph") and hetpy.has_condensed():
        # v26: H_0 / H_1 straight from the condensed matrix into the engine's value buckets (no edge list)
        t1 = time.perf_counter()
        ci = {}
        dgms = hetpy.ph_condensed(Dc, n, thr, maxdim, threads=threads, info=ci)
        t3 = time.perf_counter()
        if info is not None:
            info.update({"n": n, "threshold": thr, "edges": ci["edges"], "kept": ci["edges"], "engine": "fph",
                         "trimmed": False, "t_edges": t1 - t0, "t_trim": 0.0, "t_engine": t3 - t1, "trim_stats": {}})
        return [np.asarray(dgms[k], dtype=float).reshape(-1, 2) for k in range(maxdim + 1)]
    r, c, v = hetpy.edges_below(Dc, n, thr)
    return _from_edges(n, r, c, v, maxdim, thr, do_trim, engine, info, threads, t0, cells=cells)


def flag_persistence(n, rows, cols, vals, maxdim=2, engine="auto", trim=None, info=None, threads=0, cells=None):
    """v40: persistence diagrams H_0..H_maxdim of the flag (clique) filtration of a weighted graph: n vertices at
    value 0 (no negative edge values), edge k = {rows[k], cols[k]} at vals[k], every pair at most once, no loops; a
    simplex enters with its longest edge.  This is the Vietoris-Rips filtration when the edges are all the pairs within
    a threshold with their distances (a sparse distance matrix), without the n(n-1)/2 matrix.  Other arguments as
    vr_persistence; the cells of the cell-by-cell trimming come from the graph alone."""
    t0 = time.perf_counter()
    r = np.asarray(rows)
    c = np.asarray(cols)
    v = np.ascontiguousarray(vals, dtype=np.float64)
    if not (len(r) == len(c) == len(v)):
        raise ValueError("rows, cols, vals: one entry per edge")
    if len(r) and (min(r.min(), c.min()) < 0 or max(r.max(), c.max()) >= n or (r == c).any()):
        raise ValueError("edges: vertices in 0..n-1, no loops")
    if not np.isfinite(v).all() or (len(v) and v.min() < 0):
        raise ValueError("edge values: finite and >= 0")
    lo = np.minimum(r, c).astype(np.int32)
    hi = np.maximum(r, c).astype(np.int32)
    # the order of edges_points / edges_below: by row, then column (skipped when the list is in that order already)
    if len(lo) > 1 and not ((lo[1:] > lo[:-1]) | ((lo[1:] == lo[:-1]) & (hi[1:] > hi[:-1]))).all():
        o = np.lexsort((hi, lo))
        lo, hi, v = lo[o], hi[o], v[o]
    if len(lo) > 1 and ((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])).any():
        raise ValueError("edges: every pair at most once")
    do_trim = (maxdim >= 2) if trim is None else bool(trim)
    thr = float(v.max()) if len(v) else 0.0
    return _from_edges(int(n), lo, hi, v, maxdim, thr, do_trim, engine, info, threads, t0, cells=cells)


def _finite_points(X):
    """X as a C-contiguous float64 (n, d) array when the coordinate path applies (v28), else None."""
    if X is None or not hetpy.has_points():
        return None
    P = np.ascontiguousarray(X, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    if P.ndim != 2 or not np.isfinite(P).all():
        return None
    return P


def use_spatial_order():
    """v48: point clouds renumbered in a spatial order before their edges are made (HET_SPATIAL=0 turns it off)"""
    return os.environ.get("HET_SPATIAL", "1") != "0" and hetpy.has_points_sorted()


def use_points_cells(n):
    """v48: trim a point cloud's cells without its edge list (hetpy.trim_points_cells) where the edge list's memory
    counts; v49: from 2^18 points on (v48: 2^19).  At 3x10^5 points the time is the list's within -4% .. +4% (torus,
    mixture, cube) and the peak memory 30-58% lower; at 10^5 the cube was still 1-5% slower.  HET_POINTS_CELLS=0|1
    overrides."""
    e = os.environ.get("HET_POINTS_CELLS")
    if e is not None and e != "":
        return e != "0" and hetpy.has_trim_points()
    return n >= (1 << 18) and hetpy.has_trim_points()


def _keep_edges(info, r, c, v, p):
    """info['_keep_edges'] = True asks for the trimmed edge list (it preserves H_0..H_p by inclusion at every scale, so
    the F2 cohomology ring up to degree p too; hettda.cup reuses it instead of trimming again)."""
    if info is not None and info.get("_keep_edges"):
        info["_kept_edges"] = (np.asarray(r), np.asarray(c), np.asarray(v), int(p))


def _unperm(perm, info, dgms):
    """kept edges of a spatially renumbered point cloud back in the input numbering"""
    if info is not None and "_kept_edges" in info:
        r, c, v, p = info["_kept_edges"]
        info["_kept_edges"] = (np.asarray(perm)[r].astype(np.int32), np.asarray(perm)[c].astype(np.int32), v, p)
    return dgms


def _points_cells(P, maxdim, thr, engine, info, threads, t0):
    """v48: vr_persistence's way for a point cloud trimmed by cells without its edge list (P in its spatial order)"""
    n = P.shape[0]
    t1 = time.perf_counter()
    ci = {}
    tc = time.perf_counter()
    cl = hetpy.points_cells(P, _cell_size())
    ci["from"] = "points"
    ci["t_cells"] = time.perf_counter() - tc
    ci["no_edge_list"] = True
    hm = maxdim if use_hints() else None
    res = hetpy.trim_points_cells(P, thr, maxdim, cl, threads=threads, cell_info=ci, hint_maxdim=hm)
    r, c, v, stats = res
    _keep_edges(info, r, c, v, maxdim)
    stats = dict(stats, cells=ci)
    n_edges = stats["processed"]
    eng = _engine(engine, len(r) / max(1.0, n * (n - 1) / 2.0), maxdim)
    t2 = time.perf_counter()
    if eng == "fph" and engine == "auto":
        dgms, eng = _fph_or_fallback(n, r, c, v, maxdim, thr, threads)
    else:
        dgms = _run_engine(eng, n, r, c, v, maxdim, thr, threads)
    t3 = time.perf_counter()
    if info is not None:
        info.update({"n": n, "threshold": thr, "edges": int(n_edges), "kept": int(len(r)),
                     "engine": eng, "trimmed": True, "t_edges": t1 - t0, "t_trim": t2 - t1,
                     "t_engine": t3 - t2, "trim_stats": stats})
    return [np.asarray(dgms[k], dtype=float).reshape(-1, 2) for k in range(maxdim + 1)]


def use_hints():
    """v42: apex hints for point clouds (HET_HINTS=0 turns them off)"""
    return os.environ.get("HET_HINTS", "1") != "0" and hetpy.has_hints()


def use_cells(n, cells=None):
    """v39: trim cell by cell?  cells True / False decides; else HET_CELLS=0|1, else n >= 3 x hetpy.CELL_SIZE (below,
    the one pass is as fast: its bitsets are small already)."""
    if cells is not None:
        return bool(cells)
    e = os.environ.get("HET_CELLS")
    if e is not None and e != "":
        return e != "0"
    return n >= 3 * _cell_size()


def _cell_size():
    try:
        return max(16, int(os.environ.get("HET_CELL_SIZE", "") or hetpy.CELL_SIZE))
    except ValueError:
        return hetpy.CELL_SIZE


def _from_edges(n, r, c, v, maxdim, thr, do_trim, engine, info, threads, t0, points=None, cells=None):
    n_edges = len(r)
    t1 = time.perf_counter()
    stats = {}
    if do_trim and maxdim >= 1:
        cl = None
        ci = {}
        if use_cells(n, cells) and hetpy.has_cells():
            tc = time.perf_counter()
            if points is not None and os.environ.get("HET_CELLS_GRAPH", "0") == "0":
                cl = hetpy.points_cells(points, _cell_size())
                ci["from"] = "points"
            elif hetpy.has_graph_cells():
                # v40: no coordinates (a distance matrix, a weighted graph): the cells from the graph alone
                cl = hetpy.graph_cells(n, r, c, v, _cell_size(), threads=threads)
                ci["from"] = "graph"
            ci["t_cells"] = time.perf_counter() - tc
        hint = None
        if points is not None and use_hints():
            # v42: the point nearest the middle of each edge, the first apex candidate of its certificate (dense rows)
            th0 = time.perf_counter()
            hint = hetpy.mid_hints(points, r, c, thr, threads=threads, maxdim=maxdim)  # (v46: maxdim decides the rows)
            ci["t_hints"] = time.perf_counter() - th0
            ci["hints"] = int((hint >= 0).sum()) if hint is not None else 0
        keep, stats = hetpy.trim(n, r, c, v, maxdim, "cumulative", threads=threads, cells=cl, cell_info=ci, hint=hint)
        if cl is not None or hint is not None:
            stats = dict(stats, cells=ci)
        r, c, v = r[keep], c[keep], v[keep]
        _keep_edges(info, r, c, v, maxdim)
    eng = _engine(engine, len(r) / max(1.0, n * (n - 1) / 2.0), maxdim)
    t2 = time.perf_counter()
    if eng == "fph" and engine == "auto":
        dgms, eng = _fph_or_fallback(n, r, c, v, maxdim, thr, threads)
    else:
        dgms = _run_engine(eng, n, r, c, v, maxdim, thr, threads)
    t3 = time.perf_counter()
    if info is not None:
        info.update({"n": n, "threshold": thr, "edges": int(n_edges), "kept": int(len(r)),
                     "engine": eng, "trimmed": do_trim, "t_edges": t1 - t0, "t_trim": t2 - t1,
                     "t_engine": t3 - t2, "trim_stats": stats})
    return [np.asarray(dgms[k], dtype=float).reshape(-1, 2) for k in range(maxdim + 1)]

def landmark_edges(X, T0, T, landmarks=None, cover=None, threads=0):
    """Edge list of the landmark filtration (v29) on a point cloud X (finite coordinates).

    Landmarks Y: a greedy permutation (hetpy.greedy) with `landmarks` points or covering radius <= `cover`;
    f(x) = the landmark nearest to x; r = max |x - f(x)| (covering radius).
      T0 is None : the Vietoris-Rips filtration of Y alone (vertices = landmarks, renumbered 0..m-1).
      T0 given   : one flag filtration on all of X that is the Vietoris-Rips filtration of X below T0, and at T0
                   folds every point onto its landmark: for every edge uv of length <= T0 the edges u f(v),
                   f(u) v, f(u) f(v) and every x f(x) are added at value T0 (if not shorter already); above T0
                   only edges between landmarks (their lengths) are added.  Every point x is then dominated by
                   f(x) at all values >= T0 (the identity and f are contiguous), so the filtration is homotopy
                   equivalent above T0 to one on Y lying between VR_t(Y) and VR_{t+2r}(Y).
    Both are 2r-interleaved with VR(X): the bottleneck distance of the diagrams is at most 2r; with T0 the
    filtration equals VR(X) below T0, so every bar of VR(X) that dies before T0 is reproduced exactly (and the
    births of the bars born before T0 and alive at T0 as well).
    Cost: above T0 every landmark is joined to the landmarks within the threshold, so the rows of the landmarks
    span the whole vertex order; the trimming time grows with (landmark edges) x n / 64 words.  Torus, 100000
    points, 2000 landmarks, T0 = 0.1386: 61 s; for very large X use T0 = None (landmarks only) or fewer landmarks.
    Returns (n_vertices, rows, cols, vals, threshold, info)."""
    P = _finite_points(X)
    if P is None:
        raise ValueError("landmark filtrations need a point cloud with finite coordinates")
    n = P.shape[0]
    order, lam, near, dist, r = hetpy.greedy(P, m=landmarks, cover=cover)
    Y = np.sort(order)
    m = len(Y)
    info = {"landmarks": int(m), "cover": float(r), "bound": 2.0 * float(r)}
    if T0 is None:
        PY = np.ascontiguousarray(P[Y])
        thr = hetpy.enclosing_radius_points(PY) if T is None else float(T)
        ry, cy, vy = hetpy.edges_points(PY, thr, threads=threads)
        info.update({"mode": "landmarks", "exact_below": 0.0})
        return m, ry, cy, vy, thr, info
    T0 = float(T0)
    r0, c0, v0 = hetpy.edges_points(P, T0, threads=threads)  # VR(X) below T0 (keys u * n + v increasing)
    k0 = r0.astype(np.int64) * n + c0
    f = near.astype(np.int64)
    a = np.concatenate([r0, f[r0], f[r0], np.arange(n)]).astype(np.int64)
    b = np.concatenate([f[c0], c0.astype(np.int64), f[c0], f])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi
    k1 = np.unique(lo[keep] * n + hi[keep])
    if len(k0):
        pos = np.searchsorted(k0, k1)
        pos[pos >= len(k0)] = 0
        k1 = k1[k0[pos] != k1]  # folding edges that are not already edges of length <= T0
    PY = np.ascontiguousarray(P[Y])
    if T is None:
        thr = max(T0, hetpy.enclosing_radius_points(PY))
    else:
        thr = max(T0, float(T))
    ry, cy, vy = hetpy.edges_points(PY, thr, threads=threads)
    sel = vy > T0
    ya, yb = Y[ry[sel]].astype(np.int64), Y[cy[sel]].astype(np.int64)
    k2 = np.minimum(ya, yb) * n + np.maximum(ya, yb)
    v2 = vy[sel]
    if len(k1) and len(k2):
        pos = np.searchsorted(k1, k2)
        pos[pos >= len(k1)] = 0
        new = k1[pos] != k2  # landmark pairs already folded at T0 keep the value T0
        k2, v2 = k2[new], v2[new]
    rows = np.concatenate([r0, (k1 // n).astype(np.int32), (k2 // n).astype(np.int32)])
    cols = np.concatenate([c0, (k1 % n).astype(np.int32), (k2 % n).astype(np.int32)])
    vals = np.concatenate([v0, np.full(len(k1), T0), v2])
    info.update({"mode": "hybrid", "exact_below": T0, "edges_exact": int(len(r0)), "edges_fold": int(len(k1)),
                 "edges_landmark": int(len(k2))})
    return n, rows.astype(np.int32), cols.astype(np.int32), vals, thr, info


def vr_persistence_approx(X, maxdim=2, threshold=None, landmarks=None, cover=None, exact_below=None,
                          engine="auto", trim=None, info=None, threads=0):
    """Approximate Vietoris-Rips persistence of a large point cloud with a proven error bound (v29).

    landmarks / cover: size or covering radius r of the greedy landmark set.  exact_below=T0: exact below T0
    (see landmark_edges).  The returned diagrams are at bottleneck distance <= 2r from the exact ones
    (info['bound']); with T0, the bars that die before T0 are exact.  The (sparse) filtration itself is computed
    exactly by trimming + the built-in engine, like vr_persistence."""
    t0 = time.perf_counter()
    do_trim = (maxdim >= 2) if trim is None else bool(trim)
    n, r, c, v, thr, li = landmark_edges(X, exact_below, threshold, landmarks=landmarks, cover=cover,
                                         threads=threads)
    sub = {}
    d = _from_edges(n, r, c, v, maxdim, thr, do_trim, engine, sub, threads, t0)
    if info is not None:
        info.update(sub)
        info.update(li)
    return d
