"""Pre-enumeration certificates. Never use a characteristic-zero test for F2 or Z."""

from .graph import Graph, Cut, as_graph, check_degree, no_cut, verify_universal

__all__ = ["Graph", "Cut", "plan_stop", "verify_universal", "COMMON", "SPECTRAL"]

COMMON = ("auto", "none", "cone", "radial", "dismantle", "universal", "best")
SPECTRAL = ("abm", "lew")


def plan_stop(
    graph, k, *, coefficients="Z", method="auto", anchors=None, dense_limit=2048, spectral_limit=1200, effort=4
):
    """Plan on Graph or (n, edges) with all vertices born at 0, without building simplices.

    The certificate covers degrees 1..k, including connectivity when n>0.
    An infinite radius means there is no certified shortcut. The earliest flag
    only concerns the named sufficient condition, not homology itself.
    """
    g = as_graph(graph)
    c = _choose(
        g,
        k,
        coefficients=coefficients,
        method=method,
        anchors=anchors,
        dense_limit=dense_limit,
        spectral_limit=spectral_limit,
        effort=effort,
    )
    if c.found and c.scope == "all" and not verify_universal(g, c):
        raise ArithmeticError("unverified homology cutoff")
    if c.scope != "all" and coefficients not in ("Q", "R"):
        raise ArithmeticError("wrong coefficient scope")
    return c


def _choose(
    graph, k, *, coefficients="Z", method="auto", anchors=None, dense_limit=2048, spectral_limit=1200, effort=4
):
    """Choose a sufficient threshold. All certificates see the original graph."""
    check_degree(k)
    g = as_graph(graph)
    if coefficients not in ("Z", "Q", "R", "F2"):
        raise ValueError("coefficients must be Z, Q, R or F2")
    real = coefficients in ("Q", "R")
    if method in ("abm", "lew") and not real:
        raise ValueError("a real spectral bound alone cannot certify Z or F2; use auto or stars")
    if method == "none":
        return no_cut(g.n, k, "disabled")
    if method == "cone":
        return g.cone(k)
    if method in ("dismantle", "radial"):
        from .peel import dismantle

        return dismantle(g, k, radial=method == "radial", dense_limit=dense_limit)
    if method == "stars":
        if anchors is None:
            raise ValueError("supply anchor indices, or use auto for a search")
        return g.anchors(k, anchors)
    if method not in ("auto", "best", "universal", "abm", "lew"):
        raise ValueError("unknown method")
    if method in ("abm", "lew"):
        from .spectral import spectral_stop

        return spectral_stop(g, k, method, limit=spectral_limit)
    if method == "auto":
        from .quick import quick

        u = quick(g, k, dense_limit, effort)
    else:
        u = g.universal(k, dense_limit=dense_limit, effort=effort)
    if anchors is not None:
        other = g.anchors(k, anchors)
        if other.radius < u.radius:
            u = other
    if method == "best" and u.radius > 0:
        from .peel import dismantle

        other = dismantle(g, k, dense_limit=dense_limit)
        if other.radius < u.radius:
            u = other
    if method == "best" and real and g.n <= spectral_limit and u.radius > 0:
        from .spectral import spectral_stop

        candidate = spectral_stop(g, k, "lew", limit=spectral_limit, before=u.radius)
        if candidate.radius < u.radius:
            return candidate
    return u
