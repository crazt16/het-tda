"""Apply a certificate to the original edge table before HET trims it.

Keep the input and analysis horizon on Result untouched. Other tools (cycles,
cochains, or a request for a higher degree) need the original filtration.
"""

from math import inf
from time import perf_counter

import numpy as np
import hetph

from . import COMMON, Graph, plan_stop


def summary(g, cut):
    """Small JSON-safe metadata, never serialize the full deletion sequence."""
    evidence = cut.detail.get("evidence", cut.detail.get("reason"))
    if not evidence and cut.method in ("stars", "cone"):
        evidence = {
            "anchors": [int(x) for x in cut.detail["anchors"]],
            "miss_at_most": int(cut.detail.get("miss", 0)),
        }
    return {
        "method": cut.method,
        "radius": cut.radius if cut.found else None,
        "scope": cut.scope if cut.found else None,
        "earliest": bool(cut.earliest),
        "input_edges": len(g.w),
        "prefix_edges": int(np.count_nonzero(g.w < cut.radius)),
        "evidence": evidence,
    }


def plan_edges(n, u, v, w, k, method, coefficients):
    g = Graph((n, dict(u=u, v=v, w=w)))
    cut = plan_stop(g, k, coefficients=coefficients, method=method)
    return g, cut, summary(g, cut)


def source(prep):
    from ..pipeline import Result

    return Result(
        [],
        prep["kind"],
        prep["n"],
        prep["threshold"],
        points=prep.get("points"),
        notes=list(prep["notes"]),
        index=prep.get("index"),
        D=prep.get("D"),
        edges=prep.get("edges"),
        params=prep["params"],
    )


def plan_prepared(prep, method, coefficients="F2"):
    """No simplex enumeration. Uses exactly the edge values of the analysis."""
    from ..cycles import edge_list

    return plan_edges(*edge_list(source(prep)), int(prep["params"]["maxdim"]), method, coefficients)


def finish_f2(diagrams, t, n):
    """Terminate positive degrees and all but one ordinary H0 component at t."""
    if not np.isfinite(t):
        return diagrams
    out = []
    for k, dgm in enumerate(diagrams):
        d = np.array(dgm, dtype=float, copy=True).reshape(-1, 2)
        live = np.isinf(d[:, 1])
        if k == 0 and n:
            if not live.any():
                raise ArithmeticError("expected an essential ordinary H0 class")
            live[np.argmax(live)] = False
        d[live, 1] = t
        out.append(d[d[:, 0] < d[:, 1]])
    return out


def _use_planner(prep, k):
    """Cost heuristic only. A sample can never certify vanishing.

    A continuous cloud at its enclosing radius already finishes near the
    cone scale. Avoid converting this fast path to a full edge table unless
    repeated scales suggest a large block can be skipped, or k is high.
    Sampling vertex pairs without replacement avoids artificial weight ties.
    """
    n = prep["n"]
    if n > 2048:
        return False
    if prep.get("edges") is not None or n < 48 or k >= 4:
        return True
    if prep.get("points") is not None and k <= 2:
        return False
    if k >= 3 and prep["params"].get("threshold") is not None:
        return True
    idx = np.linspace(0, n - 1, 32, dtype=int)
    i, j = np.triu_indices(len(idx), 1)
    if prep.get("points") is not None:
        x = prep["points"][idx]
        diff = x[i] - x[j]
        values = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    else:
        values = prep["D"][idx[i], idx[j]]
    sample = values[values <= prep["threshold"]]
    return len(sample) >= 8 and len(np.unique(sample)) * 16 <= len(sample) * 15


def stopped_f2(prep, info):
    """Return None when the ordinary optimized pipeline should handle the input."""
    p = prep["params"]
    method = p.get("early_stop", "auto")
    md, n = int(p["maxdim"]), prep["n"]
    if method not in COMMON:
        raise ValueError("F2 조기 종료 방법을 확인하세요. abm, lew는 유리수 계산 전용입니다.")
    if method == "none" or md < 1:
        return None
    # Some consumers explicitly request a trimmed subcomplex valid *through*
    # the upper endpoint. A strict prefix cannot satisfy that contract.
    if p.get("keep_edges") and md >= 2:
        info["early_stop"] = {"method": "none", "radius": None, "evidence": "keep_edges"}
        return None
    # Keep the large-cloud and low-degree streaming paths. Users can opt in
    # to a specific certificate on these inputs, including on sparse graphs.
    if method == "auto" and not _use_planner(prep, md):
        info["early_stop"] = {"method": "none", "radius": None, "evidence": "auto-skip"}
        return None
    start = perf_counter()
    g, cut, meta = plan_prepared(prep, method)
    info["early_stop"] = meta
    info["t_plan"] = perf_counter() - start
    if not cut.found:
        return None
    _, e = g.prefix(cut.radius)
    if not len(e["w"]):
        dg = [[(0.0, inf)] * n] + [[] for _ in range(md)]
        info.update(kept=0, t_trim=0.0, t_ph=0.0)
    else:
        dg = hetph.flag_persistence(n, e["u"], e["v"], e["w"], maxdim=md, info=info, threads=int(p["threads"]))
    info["edges"] = len(g.w)
    info["threshold"] = float(prep["threshold"])
    return finish_f2(dg, cut.radius, n)
