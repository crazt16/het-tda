"""Certified ABM and Lew stopping rules for characteristic zero.

H = complement of the threshold graph; its largest Laplacian eigenvalues are mu_i.
ABM asks (k+1)*mu_1 < n. Lew asks sum(mu[:k+1]) < n.
Floating point can guide the search but every positive decision has an integer check.
"""

from dataclasses import dataclass
from math import inf
import numpy as np
from .graph import Cut, as_graph, check_degree, no_cut


@dataclass(frozen=True)
class Decision:
    # +1 strictly satisfies, -1 violates, 0 inconclusive.
    status: int
    evidence: str
    lower: float
    upper: float
    exact_bound: object = None


def _params(n, k, method):
    check_degree(k)
    if method == "abm":
        return 1, k + 1
    if method == "lew":
        return min(n, k + 1), 1
    raise ValueError("method must be abm or lew")


def _clique_components(H, d):
    # Exact spectrum of a disjoint union of complete graphs.
    left = np.ones(len(H), dtype=bool)
    values = []
    for v in range(len(H)):
        if not left[v]:
            continue
        idx = H[v].copy()
        idx[v] = True
        a = int(d[v]) + 1
        if not left[idx].all() or np.any(d[idx] != a - 1):
            return
        if a > 1 and not np.all(H[np.ix_(idx, idx)] | np.eye(a, dtype=bool)):
            return
        left[idx] = False
        values.extend([a] * (a - 1))
    return sorted(values, reverse=True)


def _bounds(H, d, q, factor):
    n = len(H)
    D = int(d.max(initial=0))
    if not D:
        return Decision(1, "empty complement", 0, 0, 0)
    total = int(d.sum())
    high = int(np.partition(d, n - q)[-q:].sum())
    # A star is a subgraph, diagonal subspaces give a Ky Fan lower bound.
    # L <= 2D, L <= nI and tr(L)=total.
    lower = factor * max(D + 1, high)
    upper = factor * min(q * n, 2 * high, total)
    if lower == upper:
        return Decision(1 if upper < n else -1, "matching integer bounds", lower, upper, upper)
    if lower >= n:
        return Decision(-1, "star or diagonal lower bound", lower, upper, lower)
    if upper < n:
        return Decision(1, "degree or trace upper bound", lower, upper, upper)
    vals = _clique_components(H, d)
    if vals is not None:
        cost = factor * sum(vals[:q])
        return Decision(1 if cost < n else -1, "complete components", cost, cost, cost)
    return Decision(0, "bounds overlap", lower, upper)


def _laplacian(H, d):
    L = -H.astype(np.int64)
    np.fill_diagonal(L, d)
    return L


def _positive_definite(L, m):
    """Exact Sylvester test via fraction-free symmetric elimination, modest n only."""
    n = len(L)
    A = [[int(i == j) * n - m * int(L[i, j]) for j in range(n)] for i in range(n)]
    prev = 1
    for i in range(n):
        pivot = A[i][i]
        if pivot <= 0:
            return False
        for j in range(i + 1, n):
            for a in range(j, n):
                z = (pivot * A[j][a] - A[j][i] * A[i][a]) // prev
                A[j][a] = A[a][j] = z
        prev = pivot
    return True


def _economic(H, k, method):
    """Cheap guide; a positive result here NEVER by itself triggers any cut."""
    n = len(H)
    if n <= 1:
        return True
    q, m = _params(n, k, method)
    d = H.sum(axis=1, dtype=np.int64)
    b = _bounds(H, d, q, m)
    if b.status:
        return b.status == 1
    L = _laplacian(H, d).astype(np.float64)
    try:
        if method == "abm":
            # Cholesky only needs the sign unless we are numerically near equality.
            L *= -m
            L.flat[:: n + 1] += n - 1e-11 * max(n, 1)
            np.linalg.cholesky(L)
            return True
        try:
            from scipy.linalg import eigh

            top = eigh(L, eigvals_only=True, subset_by_index=[n - q, n - 1], check_finite=False)
        except ImportError:
            top = np.linalg.eigvalsh(L)[-q:]
        return float(top.sum()) < n - 1e-11 * max(n, 1)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return False


def _round_checked(V, S):
    """Round to an integer matrix with squared row norms below 2**60.

    This guarantees every partial sum of the subsequent signed Gram products
    fits int64 by Cauchy-Schwarz. Check row squares in safe chunks as well.
    """
    if not np.isfinite(V).all() or np.max(np.abs(V), initial=0.0) * S >= 2**29:
        return None
    F = np.ascontiguousarray(np.rint(V * S), dtype=np.int64)
    largest = int(np.abs(F).max(initial=0))
    chunk = max(1, (2**59) // max(1, largest**2))
    acc = np.zeros(len(F), dtype=np.int64)
    for i in range(0, F.shape[1], chunk):
        piece = F[:, i : i + chunk]
        acc += np.einsum("ij,ij->i", piece, piece, dtype=np.int64)
        if np.any(acc >= 2**60):
            return None
    return F


def _lower_witness(L, X, factor):
    """Rational subspace trace tr((V'V)^-1 V' L V) is a Ky Fan lower bound."""
    from fractions import Fraction

    n, q = X.shape
    if q > 12:
        return
    V = _round_checked(X, 1 << 23)
    if V is None:
        return
    # Do not assume normalized eigenvectors, even for a lower witness.
    if int(np.abs(V).max(initial=0)) ** 2 * n >= 2**62:
        return
    gram = V.T @ V
    # ||L|| <= n. This also bounds the absolute sum of products in every
    # entry of V' L V using Cauchy-Schwarz. Guard before multiplying.
    if int(np.diag(gram).max()) * n >= 2**61 or int(np.abs(V).max()) * 2 * n >= 2**61:
        return
    M = V.T @ (L @ V)
    work = [[Fraction(int(x)) for x in row] for row in np.hstack([gram, M])]
    for i in range(q):
        x = work[i][i]
        if not x:
            return
        work[i] = [t / x for t in work[i]]
        for j in range(q):
            if j == i:
                continue
            y = work[j][i]
            if y:
                work[j] = [a - y * b for a, b in zip(work[j], work[i])]
    bound = factor * sum(work[i][q + i] for i in range(q))
    return bound.numerator, bound.denominator


def _upper_witness(L, e, U, q, factor):
    """Quantized positive and negative factors with a rigorously bounded residual.

    L = (t I + P P' - N N' + R)/S^2. The top q eigenvalue sum is at most
    (q*(t+||R||_infty)+tr(P P'))/S^2. Only integer arithmetic decides the sign.
    """
    n = len(e)
    if np.max(np.abs(e), initial=0.0) > 2 * n:
        return
    for shift in (22, 23, 24, 21, 20, 18):
        S = 1 << shift
        den = S * S
        if n * den >= 2**60:
            continue
        t = min(n * den, max(0, int(round(float(e[-q]) * den))))
        delta = e - (t / den)
        G = _round_checked(U * np.sqrt(np.abs(delta)), S)
        if G is None:
            continue
        positive = delta > 0
        signed = G.copy()
        signed[:, ~positive] *= -1
        R = L * den
        R.flat[:: n + 1] -= t
        R -= signed @ G.T
        a = np.abs(R)
        if int(a.max(initial=0)) * n >= 2**62:
            continue
        err = int(a.sum(axis=1, dtype=np.int64).max(initial=0))
        P = G[:, positive]
        # Sum row norms using Python integers so that the trace cannot overflow.
        tr = sum(int(x) for x in np.einsum("ij,ij->i", P, P, dtype=np.int64))
        bound = factor * (q * (t + err) + tr)
        yield bound, den, err, shift
        # Only pay for extra precision when a decision is nearly possible.
        if bound < n * den or bound - n * den > 4 * factor * q * err or shift >= 24:
            break


def decide(H, k, method="abm", *, exact_limit=52):
    """Strict one-radius criterion for a simple symmetric complement adjacency."""
    H = np.asarray(H, dtype=bool)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.diagonal().any() or not np.array_equal(H, H.T):
        raise ValueError("provide the adjacency of a simple undirected complement")
    n = len(H)
    q, m = _params(n, k, method)
    if n <= 1:
        return Decision(1, "trivial vertex set", 0, 0)
    d = H.sum(axis=1, dtype=np.int64)
    b = _bounds(H, d, q, m)
    if b.status:
        return b
    L = _laplacian(H, d)
    if method == "abm" and n <= exact_limit:
        ok = _positive_definite(L, m)
        return Decision(1 if ok else -1, "exact leading minors", b.lower, b.upper)
    try:
        e, U = np.linalg.eigh(L.astype(float))
    except np.linalg.LinAlgError:
        return b
    if not (np.isfinite(e).all() and np.isfinite(U).all()):
        return b
    lo, hi = b.lower, b.upper
    low = _lower_witness(L, U[:, -q:], m)
    if low is not None:
        a, c = low
        lo = max(lo, a / c)
        if a >= n * c:
            return Decision(-1, "integer Rayleigh witness", lo, hi, (a, c))
    for a, c, err, s in _upper_witness(L, e, U, q, m):
        hi = min(hi, a / c)
        if a < n * c:
            return Decision(1, "integer residual", lo, hi, (a, c, err, s))
    return Decision(0, "strict comparison unresolved", lo, hi)


def spectral_stop(graph, k, method="abm", *, limit=1200, before=inf):
    """Find the first certified spectral cutoff in [0, before).

    When earliest is True, the predecessor (if any) was also proved to fail.
    An unresolved comparison delays the answer or returns no certificate.
    """
    g = as_graph(graph)
    n = g.n
    q, m = _params(n, k, method)
    if n <= 1:
        return Cut(0.0, "trivial", k, n, {}, True)
    if n > limit:
        return no_cut(n, k, "spectral vertex budget", rule=method)
    # Graphs that never reach the required density avoid dense materialization.
    if method == "abm":
        max_missing = n - 1 - int((np.bincount(g.u, minlength=n) + np.bincount(g.v, minlength=n)).min())
        if max_missing >= 1 and (max_missing + 1) * m >= n:
            return no_cut(n, k, "the final complement contains a prohibitive star", rule=method)
    times = g.times()
    end = int(np.searchsorted(times, before))
    if not end:
        return no_cut(n, k, "empty interval", rule=method)
    queries = {}

    def check(i):
        if i not in queries:
            queries[i] = decide(g.complement(float(times[i])), k, method)
        return queries[i]

    lo, hi = 0, end
    scouts = 0
    while lo < hi:
        mid = (lo + hi) // 2
        scouts += 1
        if _economic(g.complement(float(times[mid])), k, method):
            hi = mid
        else:
            lo = mid + 1
    # Recover if the approximate decision went the wrong way, including equality.
    i = min(lo, end - 1)
    if check(i).status == 1:
        if i and check(i - 1).status == 1:
            lo, hi = 0, i - 1
        else:
            lo = hi = i
    else:
        lo, hi = i + 1, end
    while lo < hi:
        mid = (lo + hi) // 2
        if check(mid).status == 1:
            hi = mid
        else:
            lo = mid + 1
    if lo >= end:
        return no_cut(
            n,
            k,
            "no verified crossing",
            rule=method,
            verified=len(queries),
            unresolved=any(x.status == 0 for x in queries.values()),
        )
    ans = check(lo)
    if ans.status != 1:
        raise ArithmeticError("missing spectral certificate")
    prev = check(lo - 1) if lo else None
    details = dict(
        cost_lower=ans.lower,
        cost_upper=ans.upper,
        evidence=ans.evidence,
        exact_bound=ans.exact_bound,
        probes=scouts,
        verified=len(queries),
        previous=None if prev is None else float(times[lo - 1]),
        previous_evidence=None if prev is None else prev.evidence,
    )
    return Cut(float(times[lo]), method, k, n, details, prev is None or prev.status == -1)
