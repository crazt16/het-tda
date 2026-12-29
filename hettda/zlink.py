"""비틀림 류를 스케일 사이로 잇기 (hettda/torsion.py가 씁니다).

het/ztor.cpp는 스케일마다의 비틀림 군 T_t = Z/d1 + ... + Z/dr 와, 앞 스케일의 군에서 이 군으로 가는 사상(정수 행렬)을 줍니다.
유한 아벨군의 열은 일반으로는 막대로 쪼개지지 않지만, 소수 p마다 층 L_j(t) = p^j T_t / p^(j+1) T_t 는 F_p 벡터공간이고 사상을
따라가므로 층마다 진짜 바코드가 있습니다. p를 곱하는 사상 L_j -> L_(j+1) 은 전사이고, 전사가 있으면 태어나는 때가 같은 막대끼리
죽는 순서대로 짝이 지어집니다(Bauer-Lesnick의 유도된 짝짓기). 그래서 태어난 때가 b인 류 하나가 (e1 >= e2 >= ...) 로 적힙니다:
b부터 e_j 전까지 위수가 p^j 이상. 스케일 t에서 살아 있는 류들의 위수를 모으면 그 스케일의 군과 똑같습니다.

아주 큰 위수는 소인수분해가 안 될 수 있습니다. 그때는 서로소인 수들로만 나누어 소수처럼 다루고, 계산 중에 역원이 없는 수가
나오면 그것이 곧 인수이므로 나누어 다시 합니다. 끝까지 그런 수가 없으면 숨은 인수 모두에 대해 맞는 답입니다."""
from functools import lru_cache
from math import gcd

import numpy as np


class _Factor(Exception):
    pass


@lru_cache(maxsize=1)
def _small_primes(limit=1 << 16):
    s = np.ones(limit, bool)
    s[:2] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].tolist()


def is_prime(n):
    """밀러-라빈 (3.3 * 10^24 아래에서는 증명, 그 위에서는 거의 확실한 소수)."""
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if n < 2:
        return False
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _root(n, k):
    x = 1 << (n.bit_length() // k + 1)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def _rho(n, steps=1 << 17):
    """합성수 n의 인수 하나 (폴라드 로, 브렌트 방식). 정한 걸음 안에 못 찾으면 None."""
    for c in (1, 3, 5):
        y, r, q, done = 2, 1, 1, 0
        while done < steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k, g = 0, 1
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += 128
            if g == n:
                g = 1
                while g == 1:
                    ys = (ys * ys + c) % n
                    g = gcd(abs(x - ys), n)
            if g == n:
                break
            if g > 1:
                return g
            done += r
            r *= 2
    return None


@lru_cache(maxsize=65536)
def _strip(d):
    """-> (작은 소인수들, 나머지)"""
    ps = []
    for p in _small_primes():
        if p * p > d:
            break
        if d % p == 0:
            ps.append(p)
            while d % p == 0:
                d //= p
    if 1 < d < 1 << 32:
        ps.append(d)
        d = 1
    return tuple(ps), d


def coprime_base(ds):
    """서로소인 수들(1보다 큼): ds의 수는 모두 이들의 거듭제곱의 곱. 찾을 수 있는 한 소수입니다."""
    primes, rest, out = set(), [], []
    for d in set(ds):
        ps, d = _strip(d)
        primes.update(ps)
        if d > 1:
            rest.append(d)
    while rest:
        d = rest.pop()
        for p in primes:
            while d % p == 0:
                d //= p
        if d == 1:
            continue
        if is_prime(d):
            primes.add(d)
            continue
        k = next((k for k in range(d.bit_length() // 16, 1, -1) if _root(d, k) ** k == d), None)
        if k:
            rest.append(_root(d, k))
            continue
        for i, b in enumerate(out):
            g = gcd(b, d)
            if g > 1:
                del out[i]
                rest += [x for x in (g, b // g, d // g) if x > 1]
                break
        else:
            f = _rho(d) if d.bit_length() < 140 else None
            if f:
                rest += [f, d // f]
            else:
                out.append(d)
    big = []
    for b in out:       # 나중에 찾은 소수가 앞서 남긴 수를 나누는 경우
        for p in primes:
            while b % p == 0:
                b //= p
        if b > 1:
            big.append(b)
    return sorted(primes) + sorted(big)


def _independent(cols, b):
    """앞의 열들과 독립인 열 표시 (mod b). b는 소수처럼 다루고, 아니라는 것이 드러나면 인수를 던집니다."""
    piv, ind = {}, []
    for c in cols:
        ok = False
        for r in range(len(c)):
            x = c[r] % b
            if not x:
                continue
            if r in piv:
                c = [(a - x * z) % b for a, z in zip(c, piv[r])]
                continue
            g = gcd(x, b)
            if g != 1:
                raise _Factor(g)
            i = pow(x, -1, b)
            piv[r] = [a * i % b for a in c]
            ok = True
            break
        ind.append(ok)
    return ind


def _link1(steps, end, b):
    vec, birth, prev, classes = [], [], [], {}    # vec: 살아 있는 원소들(먼저 태어난 것부터)의 지금 군에서의 좌표 mod b
    for t, ds, M in steps:
        e = []
        for d in ds:
            k = 0
            while d % b == 0:
                d //= b
                k += 1
            g = gcd(d, b)
            if g != 1:
                raise _Factor(g)
            e.append(k)
        rows = sorted((i for i in range(len(ds)) if e[i]), key=lambda i: -e[i])
        ex = [e[i] for i in rows]
        new = [[sum(M[i][j] * x for x, j in zip(v, prev)) % b for i in rows] for v in vec]
        top, cnt, keep = (ex[0] if ex else 0), [], []
        for j in range(top):                       # 층 j의 좌표는 지수가 j보다 큰 직합 성분들
            r = sum(x > j for x in ex)
            ind = _independent([v[:r] for v in new], b)
            c = {}
            for x, o in zip(birth, ind):
                c[x] = c.get(x, 0) + o
            c[t] = r - sum(ind)
            cnt.append(c)
            if j == 0:
                keep = ind
        for x, cl in classes.items():
            for i, q in enumerate(cl):
                for j in range(len(q)):
                    if q[j] is None and (j >= top or i >= cnt[j].get(x, 0)):
                        q[j] = t
        vec, birth = [v for v, o in zip(new, keep) if o], [x for x, o in zip(birth, keep) if o]
        if top and cnt[0][t]:
            classes[t] = [[None] * sum(cnt[j][t] > i for j in range(top)) for i in range(cnt[0][t])]
            for i in range(len(rows)):
                u = [int(i == q) for q in range(len(rows))]
                if _independent(vec + [u], b)[-1]:
                    vec.append(u)
                    birth.append(t)
        prev = rows
    return [(b, x, [end if q is None else q for q in c]) for x, cl in classes.items() for c in cl]


def link(steps, end):
    """steps: [(t, [d, ...], M), ...], M[i][j] = 앞 군의 j번째 성분에서 이 군의 i번째 성분으로 가는 사상
    -> ([(p, 태어난 때, [e1, e2, ...]), ...], 쓴 서로소 수들)"""
    out, used = [], []
    todo = coprime_base([d for _, ds, _ in steps for d in ds])
    while todo:
        b = todo.pop(0)
        try:
            out += _link1(steps, end, b)
            used.append(b)
        except _Factor as f:
            g = f.args[0]
            todo = coprime_base([g, b // g]) + todo
    return sorted(out, key=lambda c: (c[1], c[0], [-x for x in c[2]])), sorted(used)


def powers(d, base):
    """d -> base의 수들의 거듭제곱으로 (360, [2, 3, 5] -> [8, 9, 5])"""
    out = []
    for p in base:
        q = 1
        while d % p == 0:
            d //= p
            q *= p
        if q > 1:
            out.append(q)
    return out
