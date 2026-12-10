"""Run the cup computation on HET's trimmed filtration.

HET deletes an edge e only when, at every time t >= w(e), the link of e has vanishing reduced F2-homology in degrees
-1..p-1 ('cumulative' bound p).  Then K = K' u star(e) with K' n star(e) = (ends of e) * link(e), and Mayer-Vietoris
makes the inclusion K'_t -> K_t an isomorphism on H_0..H_p at every t.  Over a field the restriction
H^k(K_t) -> H^k(K'_t) is then an isomorphism for k <= p, and restriction is a ring map, so cup products landing in
degrees <= p (and any natural operation there) are the same on the trimmed filtration.  For H^1 x H^1 -> H^2: p = 2.
"""
import os
import sys

import numpy as np

from .cup import cup_persistence
from .filtration import vr_edges


def load_hetpy(het_dir=None):
    het_dir = het_dir or os.environ.get("HET_DIR")
    if het_dir and het_dir not in sys.path:
        sys.path.insert(0, het_dir)
    import hetpy  # noqa: E402
    return hetpy


def trim_edges(n, rows, cols, vals, p=2, het_dir=None, threads=0):
    """HET's trimming of a flag filtration, preserving H_0..H_p.  Returns (rows, cols, vals, stats)."""
    hetpy = load_hetpy(het_dir)
    lo = np.minimum(rows, cols).astype(np.int32)
    hi = np.maximum(rows, cols).astype(np.int32)
    v = np.ascontiguousarray(vals, dtype=np.float64)
    o = np.lexsort((hi, lo))   # HET's edge order: by row, then column
    lo, hi, v = np.ascontiguousarray(lo[o]), np.ascontiguousarray(hi[o]), np.ascontiguousarray(v[o])
    keep, stats = hetpy.trim(int(n), lo, hi, v, int(p), "cumulative", threads=threads)
    keep = np.asarray(keep, dtype=bool)
    return lo[keep], hi[keep], v[keep], stats


def cup_persistence_het(X=None, D=None, threshold=None, het_dir=None, threads=0, **kw):
    """cup_persistence on the HET-trimmed Vietoris-Rips filtration (p = 2).  Same result, smaller complex."""
    n, r, c, w, thr = vr_edges(X, D, threshold)
    tr, tc, tw, stats = trim_edges(n, r, c, w, p=2, het_dir=het_dir, threads=threads)
    res = cup_persistence(edges=(tr, tc, tw), n=n, threshold=thr, **kw)
    res.trim = {"edges": int(len(r)), "kept": int(len(tr)), "stats": stats}
    return res
