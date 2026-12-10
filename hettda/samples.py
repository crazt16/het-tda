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


SAMPLES = {
    "circle": ("잡음 낀 원 (점 300)", "points", lambda: circle(), {"maxdim": 1}),
    "two_circles": ("크기가 다른 원 두 개 (점 400)", "points", lambda: two_circles(), {"maxdim": 1}),
    "blobs": ("군집 세 개 (점 300)", "points", lambda: blobs(), {"maxdim": 1}),
    "torus": ("토러스 (점 1500, 3차원)", "points", lambda: torus(), {"maxdim": 2}),
    "sphere": ("구면 (점 600, 3차원)", "points", lambda: sphere(), {"maxdim": 2}),
    "periodic": ("주기 신호 시계열 (길이 800)", "timeseries", lambda: periodic_series()[:, None], {"maxdim": 1, "embed_dim": 2}),
    "lorenz": ("로렌츠 x(t) 시계열 (길이 6000)", "timeseries", lambda: lorenz()[:, None], {"maxdim": 1, "embed_dim": 3, "stride": 4}),
    "ring_graph": ("고리 네트워크 (꼭짓점 40)", "graph", lambda: ring_graph(), {"maxdim": 1}),
}


def make(name):
    """-> (표시 이름, raw dict, 권장 설정)"""
    label, kind, fn, params = SAMPLES[name]
    A = fn()
    if kind == "graph":
        raw = {"kind": "graph", "u": A[:, 0].astype(np.int32), "v": A[:, 1].astype(np.int32), "w": None,
               "n": int(A.max()) + 1, "names": [str(i) for i in range(int(A.max()) + 1)]}
    else:
        raw = {"kind": kind, "A": np.asarray(A, float), "cols": [f"x{j + 1}" for j in range(A.shape[1])], "n": A.shape[0]}
    return label, raw, params
