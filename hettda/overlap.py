"""Two-lag torsion image intersections over F_p, using HET transition matrices."""

from collections import deque
from fractions import Fraction
from math import inf, isfinite
from .zlink import _Lattice, is_prime


def torsion_overlap(torsion_result, k, p, long_lag, short_lag, **options):
    """Use hettda.torsion(res) or the equivalent HET-Z v1 Result. Reuses the maps.

    Intersect the images of T(t-long_lag) and T(t-short_lag)[p] in T(t),
    where T is p-primary torsion. Finite endpoints are exact Fractions.
    Preserve a computation budget's right-censoring time, when applicable.
    """
    if isinstance(torsion_result, dict):
        if "steps" not in torsion_result:
            raise ValueError("torsion result lacks transition matrices; recompute with hettda.torsion")
        steps, end = torsion_result["steps"], torsion_result["reached"]
    else:
        steps, end = torsion_result.steps, torsion_result.end
    if k not in steps:
        raise ValueError("requested dimension was not computed")
    options["end"] = min(end, options.get("end", inf))
    return lag_bars(steps[k], p, long_lag, short_lag, **options)


def _val(x, p):
    if x <= 0:
        raise ValueError("cyclic orders must be positive")
    e = 0
    while x % p == 0:
        e += 1
        x //= p
    return e, x


def _walk(steps, b):
    """소수 b의 부분만 스케일마다: (t, 직합 성분의 지수 e, 앞 성분의 좌표를 지금 좌표로 옮기는 함수)"""
    prev = []
    for t, ds, M in steps:
        ex = [_val(d, b)[0] for d in ds]
        rows = sorted((i for i in range(len(ds)) if ex[i]), key=lambda i: -ex[i])
        e = [ex[i] for i in rows]
        F = [[M[i][j] % b ** ex[i] for j in prev] for i in rows]
        yield t, e, lambda v, F=F, e=e: [sum(x * y for x, y in zip(f, v)) % b**n for f, n in zip(F, e)]
        prev = rows


def _unit(r):
    return [[int(i == j) for j in range(r)] for i in range(r)]


def _apply(cols, v, moduli):
    out = [0] * len(moduli)
    for a, col in zip(v, cols):
        if a:
            for j, c in enumerate(col):
                out[j] += a * c
    return [x % m for x, m in zip(out, moduli)]


def _compose(a, b):
    """First a, then b. None is an empty (identity) product."""
    if a is None:
        return b
    if b is None:
        return a
    return ([_apply(b[0], col, b[1]) for col in a[0]], b[1])


class _Window:
    """Queue of composable maps with a cached product on each of two stacks."""

    def __init__(self, lag, order, depth):
        self.lag = lag
        self.order, self.depth = order, depth
        self.front = []
        self.back = []
        self.source = ()

    def append(self, t, F, target):
        prev = self.back[-1][3] if self.back else None
        self.back.append((t, F, target, _compose(prev, F)))

    def _pop(self):
        if not self.front:
            while self.back:
                t, F, target, _ = self.back.pop()
                prev = self.front[-1][2] if self.front else None
                self.front.append((t, target, _compose(F, prev)))
        self.source = self.front.pop()[1]

    def images(self, t, moduli):
        start = t - self.lag
        while self.front or self.back:
            oldest = self.front[-1][0] if self.front else self.back[0][0]
            if oldest > start:
                break
            self._pop()
        if not self.source:
            return []
        left = self.front[-1][2] if self.front else None
        right = self.back[-1][3] if self.back else None
        product = _compose(left, right)
        cols = product[0] if product is not None else _unit(len(self.source))
        out = []
        for j, ex in enumerate(self.source):
            h = max(self.depth, ex - self.order)
            if h >= ex:
                continue
            m = self.p**h
            a = [x * m % q for x, q in zip(cols[j], moduli)]
            if any(a):
                out.append(a)
        return out


def _compressed(raw, scales):
    """The canonical coordinates of an element in T[p], in the chosen basis."""
    if any(x % h for x, h in zip(raw, scales)):
        raise ArithmeticError("the right-hand subgroup is not annihilated by p")
    return [x // h for x, h in zip(raw, scales)]


def _intersection(p, e, moduli, A, B):
    # In T + (F_p)^m form the span of (a,0) and (b_j,unit_j).
    # Its elements supported only in the last m coordinates are the labels
    # of combinations of B that land in A. The v1 lattice is triangular.
    if not A or not B:
        return
    r, m = len(e), len(B)
    L = _Lattice(p, list(e) + [1] * m)
    for v in A:
        L.add(v + [0] * m)
    for i, v in enumerate(B):
        row = v + [0] * m
        row[r + i] = 1
        L.add(row)
    for i in range(r, r + m):
        if L.k[i] == 0:
            col = _apply(B, L.row[i][r:], moduli)
            if any(col):
                yield col


def _extend(basis, v, p):
    for i in range(len(v)):
        x = v[i]
        if not x:
            continue
        if i not in basis:
            u = pow(x, -1, p)
            basis[i] = [y * u % p for y in v]
            return basis[i]
        v = [(a - x * b) % p for a, b in zip(v, basis[i])]
    return None


def _events(steps, p, L, l, end):
    # Merge three sorted streams. Each original arrow is evaluated once.
    pending = [deque(), deque()]
    source = []

    def ident(v):
        return v

    last = -inf
    for t, e, move in _walk(steps, p):
        t = Fraction(str(t))
        if t <= last:
            raise ValueError("event times must be strictly increasing")
        last = t
        if t >= end:
            break
        while any(q and q[0] < t for q in pending):
            u = min(q[0] for q in pending if q)
            for q in pending:
                if q and q[0] == u:
                    q.popleft()
            yield u, source, ident, False
        for q, lag in zip(pending, (L, l)):
            if q and q[0] == t:
                q.popleft()
            if lag and t + lag < end:
                q.append(t + lag)
        yield t, e, move, True
        source = e
    while any(pending):
        u = min(q[0] for q in pending if q)
        for q in pending:
            if q and q[0] == u:
                q.popleft()
        yield u, source, ident, False


def parse_overlap(p, long_lag, short_lag):
    """Validate CLI and web inputs before doing the integral reduction."""
    try:
        prime = int(str(p))
        L, lag = Fraction(str(long_lag)), Fraction(str(short_lag))
        if 2 <= prime < 2**64 and is_prime(prime) and 0 <= lag <= L and isfinite(L):
            return prime, L, lag
    except (OverflowError, ZeroDivisionError, ValueError):
        pass
    raise ValueError("교집합은 2⁶⁴ 미만의 소수 p와 유한한 지연량 L ≥ ℓ ≥ 0이 필요합니다.")


def lag_bars(steps, p, long_lag, short_lag, *, order=inf, depth=0, right_depth=0, end=inf):
    """Barcode of the moving intersection. Offsets are on the filtration time axis.
    Finite input numbers are interpreted through their decimal strings. Finite endpoints
    are exact Fractions. The event list must be the torsion result's steps[k].
    """
    if (
        not isinstance(p, int)
        or not 2 <= p < 2**64
        or not is_prime(p)
        or not (0 <= short_lag <= long_lag and isfinite(long_lag))
    ):
        raise ValueError("need a prime below 2**64 and finite lags L >= l >= 0")
    if any(not isinstance(v, int) or v < 0 for v in (depth, right_depth)) or not (
        order == inf or isinstance(order, int) and order >= 1
    ):
        raise ValueError("invalid order or depth")
    L, l = Fraction(str(long_lag)), Fraction(str(short_lag))
    if end != inf:
        end = Fraction(str(end))
    left, right = _Window(L, order, depth), _Window(l, 1, right_depth)
    left.p = right.p = p
    live, bars = [], []
    previous = []
    for t, e, move, changed in _events(steps, p, L, l, end):
        mod = [p**a for a in e]
        scales = [m // p for m in mod]
        if changed:
            F = ([move(v) for v in _unit(len(previous))], mod)
            left.append(t, F, e)
            right.append(t, F, e)
        A = left.images(t, mod)
        B = right.images(t, mod)
        basis, new = {}, []
        # Elder rule: map the old basis, reduce oldest first, then extend.
        for birth, v in live:
            raw = [x * h for x, h in zip(v, previous)]
            w = _extend(basis, _compressed(move(raw), scales), p)
            if w is None:
                bars.append((birth, t))
            else:
                new.append((birth, w))
        for x in _intersection(p, e, mod, A, B):
            v = _extend(basis, _compressed(x, scales), p)
            if v is not None:
                new.append((t, v))
        previous = scales
        live = new
    bars.extend((t, end) for t, _ in live)
    return sorted(bars)
