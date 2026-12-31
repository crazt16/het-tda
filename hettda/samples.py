"""정답이 알려진 예제 데이터."""
import numpy as np


def circle(n=300, noise=0.05, seed=0):
    r = np.random.default_rng(seed)
    t = r.uniform(0, 2 * np.pi, n)
    return np.c_[np.cos(t), np.sin(t)] + r.normal(0, noise, (n, 2))


def two_circles(n=400, noise=0.04, seed=0):
    r = np.random.default_rng(seed)
    t = r.uniform(0, 2 * np.pi, n)
    X = np.c_[np.cos(t), np.sin(t)]
    small = r.uniform(size=n) < 0.35
    X[small] = X[small] * 0.5 + [2.2, 0]
    return X + r.normal(0, noise, (n, 2))


def torus(n=1500, R=2.0, r0=0.8, noise=0.0, seed=0):
    r = np.random.default_rng(seed)
    out = []
    while len(out) < n:  # 넓이에 대해 균등 (기각 표본)
        a, b, w = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi), r.uniform(0, 1)
        if w <= (R + r0 * np.cos(b)) / (R + r0):
            out.append(((R + r0 * np.cos(b)) * np.cos(a), (R + r0 * np.cos(b)) * np.sin(a), r0 * np.sin(b)))
    return np.array(out) + r.normal(0, noise, (n, 3))


def sphere(n=600, noise=0.0, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X + r.normal(0, noise, (n, 3))



def klein_bottle(n=1500, R=2.0, r0=0.8, noise=0.0, seed=0):
    """R^4 안의 클라인 병: ((R + r0 cos p) cos t, (R + r0 cos p) sin t, r0 sin p cos(t/2), r0 sin p sin(t/2)).
    F2 베티수 (1, 2, 1)이 토러스와 같고 cup 상도 H^2 전체로 같지만, Sq^1 : H^1 -> H^2 (제곱 a -> a u a)가 0이 아닙니다."""
    r = np.random.default_rng(seed)
    t, p = r.uniform(0, 2 * np.pi, (2, n))
    X = np.c_[(R + r0 * np.cos(p)) * np.cos(t), (R + r0 * np.cos(p)) * np.sin(t), r0 * np.sin(p) * np.cos(t / 2),
              r0 * np.sin(p) * np.sin(t / 2)]
    return X + r.normal(0, noise, X.shape)

def wedge(n=800, R=1.5, r0=0.8, noise=0.0, seed=0):
    """S2 v S1 v S1 ('미키마우스'): 반지름 R 구면의 두 극에 반지름 r0 원이 붙은 모양.
    베티수 (1, 2, 1)이 토러스와 같지만 H1 클래스끼리의 cup product가 모두 0입니다."""
    r = np.random.default_rng(seed)
    nc = n // 7
    ns = n - 2 * nc
    S = r.normal(size=(ns, 3))
    S = R * S / np.linalg.norm(S, axis=1, keepdims=True)
    t1, t2 = r.uniform(0, 2 * np.pi, (2, nc))
    A = np.c_[r0 * np.cos(t1), 0 * t1, R + r0 + r0 * np.sin(t1)]
    B = np.c_[0 * t2, r0 * np.cos(t2), -R - r0 + r0 * np.sin(t2)]
    return np.vstack([S, A, B]) + r.normal(0, noise, (n, 3))



def branches(n=900, arms=3, noise=0.002, seed=0):
    """원점에서 뻗은 길이 1인 선분 arms개 (3: Y자, 4: X자). 국소 호몰로지 예제: 원점은 H1 = F^(arms-1)인 특이점,
    팔 위의 점은 1차원 다양체 점, 팔 끝은 경계 점."""
    r = np.random.default_rng(seed)
    a = 2 * np.pi * r.integers(0, arms, n) / arms
    t = r.uniform(0, 1, n)
    return np.c_[t * np.cos(a), t * np.sin(a)] + r.normal(0, noise, (n, 2))


def plane_line(n=3000, seed=0):
    """평면 조각 [-1,1]^2 x {0} 과 그것을 뚫는 선분 {0} x {0} x [-1,1]. 원점의 국소 호몰로지는 H1 = F^2, H2 = F."""
    r = np.random.default_rng(seed)
    m = int(n * 0.85)
    P = r.uniform(-1, 1, (m, 2))
    L = r.uniform(-1, 1, n - m)
    return np.vstack([np.c_[P, 0 * P[:, 0]], np.c_[0 * L, 0 * L, L]])


_RP2_6 = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1), (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]


def rp2_flag(suspensions=0):
    """RP^2 (6꼭짓점 삼각분할의 무게중심 세분, flag 복합체)을 suspensions번 현수한 것의 변 목록 (m, 2).
    graph flag 모드로 씁니다: analyze(E, kind="graph", graph_mode="flag", maxdim=...).
    Sq^1 : H^(1+s) -> H^(2+s) 가 0이 아닙니다 (s = suspensions)."""
    from itertools import combinations
    faces = sorted({f for t in _RP2_6 for r in (1, 2, 3) for f in combinations(sorted(t), r)},
                   key=lambda f: (len(f), f))
    idx = {f: i for i, f in enumerate(faces)}
    E = [(idx[a], idx[b]) for a in faces for b in faces if len(a) < len(b) and set(a) <= set(b)]
    nv = len(faces)
    for _ in range(int(suspensions)):
        E += [(v, nv) for v in range(nv)] + [(v, nv + 1) for v in range(nv)]
        nv += 2
    return np.array(E, dtype=np.int64)


def s2_wedge_s3_flag():
    """S^2 v S^3 (팔면체 경계와 4차원 정축체 경계를 한 점에서 붙인 flag 복합체)의 변 목록 (m, 2).
    F2 베티수 (1, 0, 1, 1)이 SRP^2 = rp2_flag(1)과 같고 cup product도 둘 다 0이지만 Sq^1 : H^2 -> H^3 은 0입니다."""
    def cross(d, base):
        vs = [0] + list(range(base, base + 2 * d - 1))       # vertex 0 shared
        return [(vs[i], vs[j]) for i in range(2 * d) for j in range(i + 1, 2 * d) if j != i + d]
    return np.array(cross(3, 1) + cross(4, 6), dtype=np.int64)


def mobius(n=1500, width=0.4, noise=0.0, seed=0):
    """R^3 안의 뫼비우스 띠 (반지름 1, 폭 2 x width). 방향을 줄 수 없습니다 (w1 != 0). H^2 = 0 이라 Sq^1로는 안 보입니다."""
    r = np.random.default_rng(seed)
    u, s = r.uniform(0, 2 * np.pi, n), r.uniform(-width, width, n)
    X = np.c_[(1 + s * np.cos(u / 2)) * np.cos(u), (1 + s * np.cos(u / 2)) * np.sin(u), s * np.sin(u / 2)]
    return X + r.normal(0, noise, X.shape)


def cylinder(n=1500, width=0.4, noise=0.0, seed=0):
    """R^3 안의 원기둥 (뫼비우스 띠와 호모토피 동치, 방향을 줄 수 있음)."""
    r = np.random.default_rng(seed)
    u, s = r.uniform(0, 2 * np.pi, n), r.uniform(-width, width, n)
    X = np.c_[np.cos(u), np.sin(u), s]
    return X + r.normal(0, noise, X.shape)


def rp2_veronese(n=2000, seed=0):
    """Veronese 사상 (x, y, z) -> (x^2, y^2, z^2, sqrt2 xy, sqrt2 xz, sqrt2 yz) 로 R^6 에 놓인 RP^2 (방향 없음)."""
    r = np.random.default_rng(seed)
    S = r.normal(size=(n, 3))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    x, y, z = S.T
    return np.c_[x * x, y * y, z * z, np.sqrt(2) * x * y, np.sqrt(2) * x * z, np.sqrt(2) * y * z]


def torus3_flag(m=4):
    """3-토러스 (Z_m^3 의 Freudenthal 삼각분할, m >= 4, flag 복합체)의 변 목록 (k, 2). cup-length 3 (a u b u c != 0)."""
    from itertools import product
    V = list(product(range(m), repeat=3))
    idx = {v: i for i, v in enumerate(V)}
    E = set()
    for v in V:
        for S in product((0, 1), repeat=3):
            if any(S):
                u = tuple((a + b) % m for a, b in zip(v, S))
                E.add((min(idx[v], idx[u]), max(idx[v], idx[u])))
    return np.array(sorted(E), dtype=np.int64)


def word_complex_flag(word="[[x,y],z]", L=4):
    """세 원(각 L개 변)의 한 점 합에 원판을 붙인 2-복합체의 flag 삼각분할, 변 목록 (k, 2).
    word: '[[x,y],z]' (cup product 모두 0, 삼중 Massey 곱 != 0), '[x,y]' (cup product != 0), 'S2' (원판 대신 구면을
    한 점에 붙임: 베티수는 같고 cup, Massey 모두 0), '' (원판 없음). 원판은 경계 고리 + 안쪽 고리 + 중심으로 나눕니다."""
    words = {"[[x,y],z]": [(0, 1), (1, 1), (0, -1), (1, -1), (2, 1), (1, 1), (0, 1), (1, -1), (0, -1), (2, -1)],
             "[x,y]": [(0, 1), (1, 1), (0, -1), (1, -1)], "": [], "S2": []}
    wd = words[word]

    def circ(g, k):
        return 0 if k % L == 0 else 1 + g * (L - 1) + (k - 1)
    nv = 1 + 3 * (L - 1)
    E = {(min(circ(g, k), circ(g, k + 1)), max(circ(g, k), circ(g, k + 1))) for g in range(3) for k in range(L)}
    if wd:
        bnd = []
        for g, sgn in wd:
            bnd += [circ(g, k) for k in range(L)] if sgn > 0 else [circ(g, L - k) for k in range(L)]
        Nb = len(bnd)
        centre = nv + Nb
        for i in range(Nb):
            u, u1 = nv + i, nv + (i + 1) % Nb
            for a, b in ((u, bnd[i]), (u, bnd[(i + 1) % Nb]), (u, u1), (u, centre)):
                E.add((min(a, b), max(a, b)))
    if word == "S2":          # octahedron boundary through vertex 0
        oc = [0] + list(range(nv, nv + 5))
        E |= {(min(oc[i], oc[j]), max(oc[i], oc[j])) for i in range(6) for j in range(i + 1, 6) if j != i + 3}
    return np.array(sorted(E), dtype=np.int64)


def so3(n=800, seed=0):
    """SO(3) = RP^3: 무작위 회전 행렬 n개를 R^9 의 점으로. F2 코호몰로지 환 F2[x]/x^4 (cup-length 3, x^2 = Sq^1 x != 0)."""
    q = np.random.default_rng(seed).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w),
                     1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w),
                     1 - 2 * (x * x + y * y)], 1)

def blobs(n=300, seed=0):
    r = np.random.default_rng(seed)
    c = np.array([[0, 0], [4, 0], [2, 3.5]])
    return c[r.integers(0, 3, n)] + r.normal(0, 0.35, (n, 2))


def lorenz(n=6000, dt=0.01, seed=0):
    """로렌츠 계의 x 성분 시계열."""
    x, y, z = 1.0, 1.0, 1.0
    out = np.empty(n)
    for i in range(n + 1000):
        dx, dy, dz = 10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z
        x, y, z = x + dt * dx, y + dt * dy, z + dt * dz
        if i >= 1000:
            out[i - 1000] = x
    return out


def periodic_series(n=800, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 50) + 0.05 * r.normal(size=n)


def ring_graph(n=40, chords=6, seed=0):
    """고리 모양 네트워크에 지름길 몇 개: (u, v) 변 목록."""
    r = np.random.default_rng(seed)
    E = {(i, (i + 1) % n) for i in range(n)}
    while len(E) < n + chords:
        a, b = r.integers(0, n, 2)
        if abs(a - b) > 2 and abs(a - b) < n - 2:
            E.add((min(a, b), max(a, b)))
    return np.array(sorted((min(a, b), max(a, b)) for a, b in E))


def _maxmin(D, n, r):
    s = [int(r.integers(len(D)))]
    d = D[s[0]].copy()
    for _ in range(n - 1):
        s.append(int(d.argmax()))
        d = np.minimum(d, D[s[-1]])
    return D[np.ix_(s, s)]


def projective_plane(n=100, seed=0):
    """사영평면 RP^2 (구면의 대척점을 붙인 것)의 측지 거리행렬: H_1 = Z/2."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(6 * n, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    D = np.arccos(np.abs(X @ X.T).clip(0, 1))
    np.fill_diagonal(D, 0)
    return _maxmin(np.minimum(D, D.T), n, r)


def moore_disc(m, n=150, seed=0, nb=60):
    """원판의 경계를 원에 m번 감아 붙인 공간(Moore 공간)의 거리행렬: H_1 = Z/m."""
    from scipy.sparse.csgraph import floyd_warshall
    r = np.random.default_rng(seed)
    q, t = np.sqrt(r.random(4 * n)), r.random(4 * n) * 2 * np.pi
    P = np.c_[q * np.cos(t), q * np.sin(t)]
    a = 2 * np.pi * np.arange(nb) / nb / m
    L = np.stack([np.c_[np.cos(a + 2 * np.pi * j / m), np.sin(a + 2 * np.pi * j / m)] for j in range(m)], 1)
    A = np.linalg.norm(P[:, None, None] - L[None], axis=3).min(2)              # 점에서 경계의 점까지 (붙인 곳 중 가까운 쪽)
    C = floyd_warshall(np.linalg.norm(L[:, None, :, None] - L[None, :, None, :], axis=4).min((2, 3)))
    B = np.stack([(A[i] + C).min(1) for i in range(len(P))])
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    D = np.minimum(D, np.stack([(B[i] + A).min(1) for i in range(len(P))]))
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, 0)
    return _maxmin(D, n, r)


def torsion_chain(n=400, seed=0, nb=60, hole=0.4):
    """원 하나에 원판을 4번 감아 붙이고, 극 둘레(각 hole)를 비운 사영평면도 그 원을 따라 붙인 공간의 거리행렬.
    원의 류는 먼저 Z/4를 만들고, 빈 곳이 메워지는 스케일부터 Z/2가 됩니다."""
    from scipy.sparse.csgraph import floyd_warshall
    r = np.random.default_rng(seed)
    a = 2 * np.pi * np.arange(nb) / nb
    q, t = np.sqrt(r.random(3 * n)), r.random(3 * n) * 2 * np.pi                    # 반지름 1인 원판, 경계 길이 2pi = 원의 4배
    X = np.c_[q * np.cos(t), q * np.sin(t)]
    L = np.stack([np.c_[np.cos((a + 2 * np.pi * j) / 4), np.sin((a + 2 * np.pi * j) / 4)] for j in range(4)], 1)
    z, t = r.uniform(0, np.cos(hole), 2 * n), r.random(2 * n) * 2 * np.pi               # 반지름 1/2인 반구, 경계 길이 pi = 원의 2배
    Y = np.c_[np.sqrt(1 - z ** 2) * np.cos(t), np.sqrt(1 - z ** 2) * np.sin(t), z]
    N = np.stack([np.c_[np.cos((a + 2 * np.pi * j) / 2), np.sin((a + 2 * np.pi * j) / 2), 0 * a] for j in range(2)], 1)
    arc = lambda u, v: np.arccos((u @ v.T).clip(-1, 1)) / 2
    A = np.concatenate([np.linalg.norm(X[:, None, None] - L[None], axis=3).min(2), np.minimum(arc(Y, N[:, 0]), arc(Y, N[:, 1]))])
    C = floyd_warshall(np.linalg.norm(L[:, None, :, None] - L[None, :, None, :], axis=4).min((2, 3)))   # 원 위의 거리 (원판을 지나도 됨)
    B = np.stack([(x + C).min(1) for x in A])
    D = np.stack([(x + A).min(1) for x in B])
    m = len(X)
    D[:m, :m] = np.minimum(D[:m, :m], np.linalg.norm(X[:, None] - X[None], axis=2))
    D[m:, m:] = np.minimum(D[m:, m:], arc(Y, Y))
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, 0)
    return _maxmin(D, n, r)


def torsion_into():
    """원 y, z와 원판들을 정해 둔 스케일에 붙인 복합체의 거리행렬: 3y = 0 (0.2), y = 3z (0.3), 3z = 0 (0.45), z = 0 (0.6).
    y가 만든 Z/3은 0.3에 z의 Z/9 안으로 들어가 3배가 되고, 0.45에 정말 사라집니다."""
    E, n, circles = {}, 7, [[0, 1, 2, 3], [0, 4, 5, 6]]
    discs = [(0.2, circles[0] * 3), (0.3, circles[0] + [0, 6, 5, 4] * 3), (0.45, circles[1] * 3), (0.6, circles[1])]
    for c in circles:
        E.update({(a, b): 0.1 for a, b in zip(c, c[1:] + c[:1])})
    for t, w in discs:                 # 경계를 w를 따라 붙인 원판: 고리 하나를 두르고 가운데 점으로 메운다
        m = len(w)
        for i in range(m):
            j = (i + 1) % m
            E.update({(n + i, w[i]): t, (n + i, w[j]): t, (n + i, n + j): t, (n + i, n + m): t})
        n += m + 1
    D = np.full((n, n), 1.0)
    for (a, b), t in E.items():
        D[a, b] = D[b, a] = min(D[a, b], t)
    np.fill_diagonal(D, 0)
    return D


def torsion_mix(seed=1):
    """서로 멀리 떨어진 다섯 조각: H_1의 비틀림 Z/2, Z/3, Z/4, Z/5, Z/9."""
    parts = [projective_plane(100, seed)] + [moore_disc(m, n, seed + m) for m, n in ((3, 150), (4, 200), (5, 250), (9, 500))]
    N = sum(map(len, parts))
    D = np.full((N, N), 10.0)
    o = 0
    for p in parts:
        D[o:o + len(p), o:o + len(p)] = p
        o += len(p)
    return D


def six_parts(parts=(190, 190, 190, 190, 190, 50)):
    """H4 = [1, 1.5) in a 1,000-point metric. At 1.5 the six parts form a join."""
    labels = np.repeat(np.arange(len(parts)), parts)
    D = np.where(labels[:, None] == labels[None, :], 2., 1.5)
    first = np.r_[0, np.cumsum(parts)][:5]
    i = np.r_[first, first + 1]
    D[np.ix_(i, i)] = np.where(labels[i, None] == labels[i], 2., 1.)
    np.fill_diagonal(D, 0.)
    return D


def circles_and_discs(circles, discs, size=4):
    """H_1을 마음대로 정한 복합체.  circles: 원마다 생기는 값,  discs: [(값, [원마다 감는 수])] -> (꼭짓점 수, 가중 간선들)
    예: circles_and_discs([1, 2], [(1, [4, 0]), (2, [0, 8]), (2, [2, -4])])   # 1에서 4x = 0,  2에서 8z = 0, 2x = 4z"""
    E, n, cyc = {}, 1, []

    def e(a, b, t):
        k = (min(a, b), max(a, b))
        E[k] = min(E.get(k, np.inf), float(t))

    for t in circles:
        vs = [0] + list(range(n, n + size - 1))
        n += size - 1
        cyc.append(vs)
        for i in range(size):
            e(vs[i], vs[(i + 1) % size], t)
    for t, c in discs:
        w = [x for g, k in enumerate(c) for _ in range(abs(k)) for x in (cyc[g] if k > 0 else [0] + cyc[g][:0:-1])]
        m = len(w)
        for i in range(m):                             # 경계를 따라 고리를 하나 두르고 가운데 점으로 메운다
            j = (i + 1) % m
            for a, b in ((n + i, w[i]), (n + i, w[j]), (n + i, n + j), (n + i, n + m)):
                e(a, b, t)
        n += m + 1 if m else 0
    return n, [(a, b, t) for (a, b), t in E.items()]


def overlap_graph(same=True, p=5, k=4):
    """At 3, identify z with x (True) or y (False). Suspend to H_k, then kill at 5."""
    relations = [(1, [p * p, 0, 0]), (2, [0, p * p, 0]), (2, [0, 0, p]),
                 (3, [p, 0, 0]), (3, [0, p, 0]), (3, [-1, 0, 1] if same else [0, -1, 1])]
    n, edges = circles_and_discs([1, 2, 2], relations)
    for _ in range(k - 1):
        edges.extend((i, j, 0.5) for i in range(n) for j in (n, n + 1))
        n += 2
    centers = range(n, n + k + 2)
    edges.extend((u, v, 5) for u in centers for v in centers if u < v)
    edges.extend((v, a, 5) for v in range(n) for i, a in enumerate(centers) if v % (k + 2) != i)
    return np.asarray(edges, dtype=float)


SAMPLES = {
    "circle": ("잡음 낀 원 (점 300)", "points", lambda: circle(), {"maxdim": 1}),
    "two_circles": ("크기가 다른 원 두 개 (점 400)", "points", lambda: two_circles(), {"maxdim": 1}),
    "blobs": ("군집 세 개 (점 300)", "points", lambda: blobs(), {"maxdim": 1}),
    "torus": ("토러스 (점 1500, 3차원)", "points", lambda: torus(), {"maxdim": 2}),
    "sphere": ("구면 (점 600, 3차원)", "points", lambda: sphere(), {"maxdim": 2}),
    "klein": ("클라인 병 (점 1500, 4차원)", "points", lambda: klein_bottle(), {"maxdim": 2}),
    "mobius": ("뫼비우스 띠 (점 1500, 3차원)", "points", lambda: mobius(), {"maxdim": 1}),
    "plane_line": ("평면을 뚫는 직선 (점 3000, 3차원)", "points", lambda: plane_line(), {"maxdim": 1}),
    "so3": ("회전 SO(3) (점 800, 9차원)", "points", lambda: so3(), {"maxdim": 3, "threshold": 2.3}),
    "rp2": ("사영평면 (점 100, 거리행렬)", "distance", lambda: projective_plane(), {"maxdim": 2}),
    "torsion_mix": ("비틀림 다섯 가지 (점 1200, 거리행렬)", "distance", lambda: torsion_mix(), {"maxdim": 1, "threshold": 1.3}),
    "torsion_into": ("Z/3이 Z/9 안으로 들어가는 복합체 (꼭짓점 55, 거리행렬)", "distance", lambda: torsion_into(), {"maxdim": 1, "threshold": 0.8}),
    "torsion_chain": ("Z/4가 Z/2로 바뀌는 공간 (점 400, 거리행렬)", "distance", lambda: torsion_chain(), {"maxdim": 1, "threshold": 1.3}),
    "early_h4": ("조기 종료 H4 (점 1000, 여섯 부분)", "distance", six_parts,
                 {"maxdim": 4, "early_stop": "best", "subsample": "none"}),
    "overlap_x": ("교집합 X · z=x (H4, p=5, L=2, ℓ=1)", "graph", lambda: overlap_graph(True),
                  {"maxdim": 4, "graph_mode": "flag", "early_stop": "auto"}),
    "overlap_y": ("교집합 Y · z=y (H4, p=5, L=2, ℓ=1)", "graph", lambda: overlap_graph(False),
                  {"maxdim": 4, "graph_mode": "flag", "early_stop": "auto"}),
    "periodic": ("주기 신호 시계열 (길이 800)", "timeseries", lambda: periodic_series()[:, None], {"maxdim": 1, "embed_dim": 2}),
    "lorenz": ("로렌츠 x(t) 시계열 (길이 6000)", "timeseries", lambda: lorenz()[:, None], {"maxdim": 1, "embed_dim": 3, "stride": 4}),
    "ring_graph": ("고리 네트워크 (꼭짓점 40)", "graph", lambda: ring_graph(), {"maxdim": 1}),
}


def make(name):
    """-> (표시 이름, raw dict, 권장 설정)"""
    label, kind, fn, params = SAMPLES[name]
    A = fn()
    if kind == "graph":
        raw = {"kind": "graph", "u": A[:, 0].astype(np.int32), "v": A[:, 1].astype(np.int32),
               "w": A[:, 2] if A.shape[1] > 2 else None, "n": int(A[:, :2].max()) + 1,
               "names": [str(i) for i in range(int(A[:, :2].max()) + 1)]}
    else:
        raw = {"kind": kind, "A": np.asarray(A, float), "cols": [f"x{j + 1}" for j in range(A.shape[1])], "n": A.shape[0]}
    return label, raw, params
