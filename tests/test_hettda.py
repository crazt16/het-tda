"""python tests/test_hettda.py  — 코어와 웹 API 점검 (빌드 후 실행)."""
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hettda  # noqa: E402
import hetph  # noqa: E402
import hetpy  # noqa: E402
from hettda import cycles, features, io as tio, pipeline, samples, significance  # noqa: E402
from hettda.distances import bottleneck, wasserstein  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

fails = []


def check(name, ok, extra=None):
    print(("ok   " if ok else "FAIL ") + name + ("" if extra is None or (isinstance(extra, str) and not extra) else " " + str(extra)), flush=True)
    if not ok:
        fails.append(name)


def pers(d):
    return np.sort(np.where(np.isinf(d[:, 1]), np.inf, d[:, 1] - d[:, 0]))[::-1]


# ---- 알려진 모양
r = hettda.analyze(samples.circle(), maxdim=1)
p1 = pers(r.dgms[1])
check("circle: one long H1 bar", p1[0] > 1.0 and p1[1] < 0.1, p1[:2])
check("circle: one essential H0", int(np.isinf(r.dgms[0][:, 1]).sum()) == 1)
r = hettda.analyze(samples.two_circles(), maxdim=1)
p1 = pers(r.dgms[1])
check("two circles: two long H1 bars", p1[1] > 0.4 and p1[2] < 0.1, p1[:3])
rt = hettda.analyze(samples.torus(), maxdim=2)
p1, p2 = pers(rt.dgms[1]), pers(rt.dgms[2])
check("torus: two long H1 bars, one long H2 bar", p1[1] > 1.0 and p1[2] < 0.5 and p2[0] > 0.6 and p2[1] < 0.2, (p1[:3], p2[:2]))
r = hettda.analyze(samples.sphere(), maxdim=2)
p1, p2 = pers(r.dgms[1]), pers(r.dgms[2])
check("sphere: no long H1, one long H2", p1[0] < 0.4 and p2[0] > 1.0, (p1[0], p2[0]))
X = samples.circle(120)
from scipy.spatial.distance import pdist, squareform  # noqa: E402
a = hettda.analyze(X, maxdim=1)
b = hettda.analyze(squareform(pdist(X)), kind="distance", maxdim=1)
check("points and distance matrix agree", all(np.allclose(np.sort(x, axis=0), np.sort(y, axis=0)) for x, y in zip(a.dgms, b.dgms)))


def check_engine_paths():
    rng = np.random.default_rng(607)
    # H1 as top dimension refines ties one edge at a time. Compare entire
    # interval pairs (including multiplicity and infinity) to cohomology.
    for n in (9, 32, 65):
        i, j = np.triu_indices(n, 1)
        for levels in (1, 2, 5):
            w = rng.integers(0, levels + 1, len(i)).astype(float)
            m = w < levels
            args = (n, i[m], j[m], w[m], 1)
            ref = hetpy.ph(*args, threads=1, method="cohomology")
            for dg in (hetpy.ph(*args, threads=1), hetpy.ph_condensed(w, n, levels - 1, 1, threads=1)):
                for expected, actual in zip(ref, dg):
                    np.testing.assert_array_equal(actual, expected)
    check("tied H1: edge list and condensed vs cohomology", True)

    # The two cliques stay disconnected through the last value. Adding just
    # the bridge last makes the final merge observable in the H0-only path.
    i, j = np.triu_indices(144, 1)
    same = (i < 72) == (j < 72)
    for bridge in (False, True):
        a, b = i[same], j[same]
        w = np.ones(len(a))
        if bridge:
            a, b, w = np.r_[a, 71], np.r_[b, 72], np.r_[w, 2.]
        d0 = hetpy.ph(144, a, b, w, 0)[0]
        np.testing.assert_array_equal(d0[:, 1], [1.] * 142 + [2. if bridge else np.inf, np.inf])
    check("H0 buckets: disconnected and late bridge", True)

    # Force a prefix split. Test both an early spanning tree and the
    # fallback with two components, with and without a last bridge.
    n = 540
    i, j = np.triu_indices(n, 1)
    same = (i < n // 2) == (j < n // 2)
    for bridge in (0.0, 2.0, np.inf):
        w = np.where(same, 0.5 + 0.001 * (j - i), 4.0)
        w[(j == i + 1) & same] = 0.25
        w[(i == n // 2 - 1) & (j == n // 2)] = bridge
        m = w <= 2
        info = {}
        expected = [0.25] * (n - 2) + ([bridge] if bridge else []) + [np.inf]
        for d in (hetpy.ph(n, i[m], j[m], w[m], 0, threads=1),
                  hetpy.ph_condensed(w, n, 2., 0, threads=1, info=info)):
            np.testing.assert_array_equal(d[0][:, 1], expected)
        assert info["edges"] == m.sum()
    check("H0 filtering: connected prefix, missing and late bridges, input counts", True)

    # The point-cloud path writes just the prefix. Include a repeated
    # point and two separated clusters that require the full-radius retry.
    line = np.arange(610, dtype=float)[:, None]
    line[8] = line[9]
    for gap in (0., 40., 5000.):
        x = np.where(line < 300, line, line + gap)
        info = {}
        actual = hetph.vr_persistence(x, maxdim=0, info=info, threads=1)[0]
        dist = pdist(x)
        expected = hetph.vr_persistence(D=dist, maxdim=0, threshold=info["threshold"], threads=1)[0]
        np.testing.assert_array_equal(actual, expected)
        assert info["edges"] == np.count_nonzero(dist <= info["threshold"])
        if hasattr(hetpy.load(), "het_h0_prefix_count"):
            a, b, v, total = hetpy._h0_prefix(x, info["threshold"], 1)
            assert total == info["edges"]
            assert (len(v) == total) == (gap == 5000.)
            partial = hetpy.ph(len(x), a, b, v, 0, threads=1)[0]
            assert np.isinf(partial[:, 1]).sum() == (2 if gap == 40. else 1)
    check("H0 point prefix: repeated point, separated clusters and exact input counts", True)

    # A dense low-valued clique is followed by a separate, late cycle.
    # Deferred insertions cannot hide that cycle or the diagonal killing it.
    n = 400
    i, j = np.triu_indices(n - 4, 1)
    w = (j - i) / n
    a = np.r_[i, 396, 396, 396, 397, 398]
    b = np.r_[j, 397, 398, 399, 398, 399]
    d = hetpy.ph(n, a, b, np.r_[w, 2., 3., 2., 2., 2.], 1, threads=1)
    np.testing.assert_array_equal(d[1], [[2., 3.]])
    check("H1 deferred buckets: late square with diagonal", True)

    # A single-edge step can clear its first triangle implicitly. In a
    # mixed filtration only the untied steps have that property.
    i, j = np.triu_indices(69, 1)
    sample = np.random.default_rng(139).uniform(size=len(i))
    for w in (sample, np.where(i % 3 == 0, 0.35, sample), np.round(sample, 1)):
        m = w <= 0.44
        args = (69, i[m], j[m], w[m], 2)
        ref = hetpy.ph(*args, threads=1, method="cohomology")
        for t in (1, 3):
            for actual, expected in zip(hetpy.ph(*args, threads=t), ref):
                np.testing.assert_array_equal(actual, expected)
    check("H2 implicit triangle clearing vs cohomology, with and without ties", True)

    x = rng.random((1051, 3))
    p, a, b, v = hetpy.edges_points_sorted(x, 0.9, threads=4)
    pairs = pdist(x[p])
    i, j = np.triu_indices(len(x), 1)
    m = pairs <= 0.9
    for actual, expected in zip((a, b, v), (i[m], j[m], pairs[m])):
        np.testing.assert_array_equal(actual, expected)
    h = [hetpy.mid_hints(x[p], a, b, 0.9, threads=t, maxdim=2) for t in (1, 4)]
    np.testing.assert_array_equal(h[0], h[1])
    check("dense rows: edges vs pdist and identical hints across thread counts", True)


check_engine_paths()
r = hettda.analyze(samples.periodic_series(), kind="timeseries", maxdim=1, embed_dim=2)
check("periodic series: one long H1 bar", pers(r.dgms[1])[0] > 1.0 and pers(r.dgms[1])[1] < 0.2)
E = samples.ring_graph(30, 0)
r = hettda.analyze(E, kind="graph", maxdim=1)
check("30-cycle graph: H1 bar (1, 10)", len(r.dgms[1]) == 1 and tuple(r.dgms[1][0]) == (1.0, 10.0), r.dgms[1])
r = hettda.analyze(np.c_[E, np.linspace(1, 2, len(E))], kind="graph", maxdim=1, graph_mode="flag")
check("weighted cycle, flag mode: one essential H1 born at the last edge", len(r.dgms[1]) == 1 and r.dgms[1][0, 0] == 2.0 and np.isinf(r.dgms[1][0, 1]))
big = np.random.default_rng(0).normal(size=(9000, 3))
pr = pipeline.prepare({"kind": "points", "A": big, "n": 9000}, {"maxdim": 2})
check("auto subsample on a large dense cloud", pr["n"] < 9000 and "cover_radius" in pr, (pr["n"], pr["notes"][-1][:40]))

# ---- 거리
def brute(a, b):
    n, m = len(a), len(b)
    C = np.zeros((n + m, n + m))
    C[:n, :m] = np.abs(a[:, None, :] - b[None, :, :]).max(2)
    C[:n, m:] = ((a[:, 1] - a[:, 0]) / 2)[:, None]
    C[n:, :m] = ((b[:, 1] - b[:, 0]) / 2)[None, :]
    for x in np.unique(C):
        rr, cc = linear_sum_assignment((C > x).astype(float))
        if (C[rr, cc] > x).sum() == 0:
            return x


rng = np.random.default_rng(1)
bad = 0
for t in range(400):
    a = np.sort(rng.random((rng.integers(1, 9), 2)), axis=1)
    b = np.sort(a + rng.normal(0, .02, a.shape), axis=1) if t % 3 == 0 else np.sort(rng.random((rng.integers(1, 9), 2)), axis=1)
    bad += abs(bottleneck(a, b) - brute(a, b)) > 1e-12
check("bottleneck = brute force on 400 random pairs", bad == 0, bad)
a = np.array([[0, 1.0], [0.2, 0.6]])
check("wasserstein to the empty diagram", abs(wasserstein(a, np.zeros((0, 2)), 2) - np.sqrt(0.5 ** 2 + 0.2 ** 2)) < 1e-12)
check("distances are 0 on equal diagrams, inf on different essential counts",
      bottleneck(rt.dgms[1], rt.dgms[1]) == 0 and wasserstein(rt.dgms[2], rt.dgms[2]) == 0 and np.isinf(bottleneck(np.array([[0, np.inf]]), np.zeros((0, 2)))))
big1 = np.sort(rng.random((5000, 2)), axis=1)
big2 = np.sort(big1 + rng.normal(0, .001, big1.shape), axis=1)
t0 = time.time()
v, err = bottleneck(big1, big2, return_error=True)
check("bottleneck on 5000-point diagrams", v < 0.01 + err and time.time() - t0 < 60, (v, err, round(time.time() - t0, 1)))

# ---- 특징
g = np.linspace(0, rt.threshold, 80)
bc = features.betti_curve(rt.dgms[1], g)
check("betti curve counts bars", all(bc[i] == sum(1 for x, y in rt.dgms[1] if x <= g[i] < y) for i in range(0, 80, 7)))
L = features.landscape(rt.dgms[1], g, 3)
check("landscape layers are ordered", (L[0] >= L[1]).all() and (L[1] >= L[2]).all() and abs(L[0].max() - pers(rt.dgms[1])[0] / 2) < rt.threshold / 79)
vec, names = features.feature_vector(rt.dgms, g, res=10, k=3)
check("feature vector", len(vec) == len(names) == 3 * (6 + 80 + 3 * 80 + 100) and np.isfinite(vec).all())

# ---- 대표 사이클: 모든 H1 막대에서 찾아지고(= 자체 축약의 쌍이 엔진의 다이어그램과 같다), 닫힌 사슬이며, birth 이전의 변만 쓴다
for nm in ("circle", "two_circles", "torus", "lorenz", "ring_graph"):
    _, raw, prm = samples.make(nm)
    res = pipeline.run_ph(pipeline.prepare(raw, prm))
    Eg = cycles.trimmed_edges(res)
    n, u, v, w = cycles.edge_list(res)
    W = {(int(x), int(y)): z for x, y, z in zip(u, v, w)}
    ok, loops = True, 0
    for i in range(len(res.dgms[1])):
        c = cycles.h1_cycle(res, i, edges=Eg)
        ed = np.array(c["edges"])
        if c["kind"] is None or not len(ed):
            ok = False
            break
        vals = [W[(min(x, y), max(x, y))] for x, y in ed]
        ok &= bool((np.bincount(ed.ravel()) % 2 == 0).all()) and max(vals) == c["birth"]
        loops += c["kind"] == "loop"
    check(f"cycles: {nm} ({len(res.dgms[1])} bars, {loops} as closed paths)", ok)
# 원뿔로 독립 확인: 사이클에 원뿔을 씌우면 그 막대가 사라진다
import hetph  # noqa: E402
_, raw, prm = samples.make("two_circles")
res = pipeline.run_ph(pipeline.prepare(raw, prm))
n, u, v, w = cycles.edge_list(res)
okc = True
for i in range(2):
    c = cycles.h1_cycle(res, i)
    vs = np.array(sorted(set(np.array(c["edges"]).ravel())), dtype=np.int32)
    d2 = hetph.flag_persistence(n + 1, np.r_[u, vs], np.r_[v, np.full(len(vs), n, np.int32)], np.r_[w, np.full(len(vs), c["birth"])], maxdim=1, trim=False)[1]
    okc &= not any(np.allclose(x, res.dgms[1][i]) for x in d2) and len(d2) == len(res.dgms[1]) - 1
check("cycles: coning off the cycle removes exactly its bar", okc)

# 모든 차수: H2 사이클은 경계가 0인 삼각형들의 모임이고 모든 막대에서 찾아진다; H0은 합쳐지는 성분
from collections import Counter  # noqa: E402


def closed(c):
    cnt = Counter()
    for s_ in c["simplices"]:
        for j in range(len(s_)):
            cnt[tuple(s_[:j] + s_[j + 1:])] += 1
    return bool(c["simplices"]) and all(x % 2 == 0 for x in cnt.values())


E2 = cycles.trimmed_edges(rt, dim=2)
okh = all(closed(cycles.cycle(rt, 2, i, edges=E2)) for i in range(len(rt.dgms[2])))
check(f"cycles: torus H2 ({len(rt.dgms[2])} bars), every one a closed surface", okh)
c2 = cycles.cycle(rt, 2, 0, edges=E2)
check("cycles: the torus's long H2 bar is a large surface", len(c2["simplices"]) > 500 and len(c2["vertices"]) > 300, len(c2["simplices"]))
rs = hettda.analyze(samples.sphere(), maxdim=2, threshold=0.9)
ce = cycles.cycle(rs, 2, 0)
check("cycles: essential H2 bar (sphere below its death scale)", np.isinf(rs.dgms[2][0, 1]) and ce["kind"] == "essential" and closed(ce))
X4 = np.random.default_rng(0).normal(size=(120, 4))
X4 /= np.linalg.norm(X4, axis=1, keepdims=True)
r4 = hettda.analyze(X4, maxdim=3)
c3 = cycles.cycle(r4, 3, 0)
check("cycles: H3 of points on a 3-sphere", len(r4.dgms[3]) >= 1 and closed(c3) and len(c3["simplices"][0]) == 4)
rb = hettda.analyze(samples.blobs(), maxdim=0)
c0 = cycles.cycle(rb, 0, 1)
check("cycles: H0 bar = a merging component", c0["kind"] == "component" and 50 < len(c0["vertices"]) < 200 and len(c0["edges"]) == 1, len(c0["vertices"]))

# ---- cup product (H1 x H1 -> H2): 바코드가 같은 토러스와 S2 v S1 v S1 을 가른다
def long_bars(d, at_least):
    return int((d[:, 1] - d[:, 0] > at_least).sum())


r_t = hettda.analyze(samples.torus(800), maxdim=2)
r_w = hettda.analyze(samples.wedge(800), maxdim=2)
c_t, c_w = hettda.cup_products(r_t), hettda.cup_products(r_w)
check("cup: torus and S2 v S1 v S1 both have two long H1 bars (> 0.6) and one long H2 bar (> 0.5)",
      long_bars(r_t.dgms[1], 0.6) == 2 and long_bars(r_w.dgms[1], 0.6) == 2 and long_bars(r_t.dgms[2], 0.5) == 1
      and long_bars(r_w.dgms[2], 0.5) == 1)
top2 = [tuple(map(float, x)) for x in r_t.dgms[1][:2]]
check("cup: torus has one long cup bar, the product of its two long H1 bars",
      len(c_t["cup"]) >= 1 and c_t["cup"][0, 1] - c_t["cup"][0, 0] > 0.3 and sorted(c_t["cup_factors"][0]) == sorted(top2),
      np.round(c_t["cup"][:2], 3).tolist())
check("cup: S2 v S1 v S1 has no cup bar", len(c_w["cup"]) == 0, np.round(c_w["cup"][:2], 3).tolist())
check("cup: H1 used for the products equals the diagram", np.allclose(np.sort(c_t["h1"], 0), np.sort(r_t.dgms[1], 0)))
r_s = hettda.analyze(samples.torus(300), maxdim=1, threshold=1.45)
a_, b_ = hettda.cup_products(r_s, trim=True), hettda.cup_products(r_s, trim=False)
check("cup: HET-trimmed filtration gives the same cup barcode (H0..H2 preserved -> ring preserved)",
      np.allclose(a_["cup"], b_["cup"]) and len(a_["pairs"]) == len(b_["pairs"]),
      f"edges {b_['kept']} -> {a_['kept']}, {b_['t']:.2f}s -> {a_['t']:.2f}s")


def cup_key(c):
    return (sorted(map(tuple, np.asarray(c["cup"]).tolist())),
            sorted((p["a"], p["b"], p["birth"], p["death"]) for p in c["pairs"]))


okf = True
for X_ in (samples.torus(800), samples.wedge(800), samples.torus(400, noise=0.08, seed=3)):
    r_ = hettda.analyze(X_, maxdim=2)
    okf &= cup_key(hettda.cup_products(r_, method="fast")) == cup_key(hettda.cup_products(r_, method="reference"))
check("cup: H2-guided method = reference (cup barcode and every pair's interval; torus, S2 v S1 v S1, noisy torus)", okf)
r_k = hettda.analyze(samples.torus(800), maxdim=2, keep_edges=True)
c_k = hettda.cup_products(r_k)
check("cup: reusing the PH run's trimmed edges (keep_edges) gives the same result", r_k.trimmed is not None
      and r_k.trimmed[3] == 2 and cup_key(c_k) == cup_key(c_t), f"{len(r_k.trimmed[0])} edges reused")
r_d = hettda.analyze(squareform(pdist(samples.torus(500, seed=7))), kind="distance", maxdim=2, keep_edges=True)
check("cup: keep_edges on a distance matrix = trimming again", cup_key(hettda.cup_products(r_d))
      == cup_key(hettda.cup_products(hettda.analyze(squareform(pdist(samples.torus(500, seed=7))), kind="distance", maxdim=2))))

# ---- 국소 호몰로지: 점마다 H_*(X, X - x)를 퍼시스턴스로 (원뿔 구성으로 HET 한 번)
from hettda import local as hlocal  # noqa: E402


def far_from(X, d, lo, hi):
    return np.flatnonzero((d > lo) & (d < hi))


rng_l = np.random.default_rng(5)
okb = True
info_b = []
for arms, want in ((3, [0, 2, 0]), (4, [0, 3, 0])):
    Yb = samples.branches(1500, arms=arms)
    rad = np.linalg.norm(Yb, axis=1)
    rb_ = hlocal.suggest_radius(X=Yb)
    arm = rng_l.choice(far_from(Yb, rad, 2.5 * rb_, 1 - 2.5 * rb_), 30, replace=False)
    ends = np.argsort(-rad)[:3]
    lb = hettda.local_homology(X=Yb, centers=np.r_[np.argmin(rad), arm, ends])
    okb &= lb.betti[0].tolist() == want and lb.types[0] == "singular" and lb.types[1:31] == ["1"] * 30 \
        and lb.types[31:] == ["boundary"] * 3
    info_b.append(f"{arms} arms: {lb.betti[0].tolist()}")
check("local: Y / X junction has H1 = F^2 / F^3, points on the arms are 1-manifold points, arm ends are boundary", okb,
      ", ".join(info_b))
P_l = samples.plane_line(4000)
rad_all = np.linalg.norm(P_l, axis=1)
cs_l = np.r_[np.argmin(rad_all), np.argsort(rad_all)[1:6], rng_l.choice(4000, 400, replace=False)]
lp = hettda.local_homology(X=P_l, maxdim=2, centers=cs_l)
lp_types = np.array(lp.types)
Pc, rad = P_l[cs_l], rad_all[cs_l]
on_line = (np.abs(Pc[:, 0]) < 1e-12) & (np.abs(Pc[:, 1]) < 1e-12)
inside = np.abs(Pc).max(axis=1) < 1 - 2.2 * lp.r              # away from the edges of the square and the segment ends
far_ = rad > 2.2 * lp.r
check("local: plane pierced by a line: the crossing has (H0, H1, H2) = (0, 2, 1), plane points '2', line points '1'",
      lp.betti[0].tolist() == [0, 2, 1] and (lp_types[inside & far_ & ~on_line] == "2").all()
      and (lp_types[inside & far_ & on_line] == "1").all() and set(lp_types[rad < 0.3 * lp.r]) == {"singular"},
      f"r = {lp.r:.3f}, {lp.counts()}, {lp.t:.1f}s")
S_l = samples.sphere(3000)
ls_ = hettda.local_homology(X=S_l, centers=40)
check("local: every point of a sphere is a 2-manifold point (40 maxmin centers)", ls_.types == ["2"] * 40 and len(set(ls_.centers)) == 40,
      ls_.counts())

# 원뿔 구성 = 상대 호몰로지: 원뿔 없이 상대 사슬 복합체 C(VR_t(B)) / C(VR_t(A))의 랭크로 센 베티수와 비교
from scipy.spatial import cKDTree  # noqa: E402


def rel_betti(P, dc, r, t, maxdim):
    m = len(P)
    D_ = squareform(pdist(P))
    adj = [set(np.flatnonzero(D_[i] <= t).tolist()) - {i} for i in range(m)]
    inner = dc < r
    simp = {0: [(i,) for i in range(m)]}
    for k in range(1, maxdim + 2):
        simp[k] = [s_ + (v,) for s_ in simp[k - 1] for v in sorted(set.intersection(*(adj[u] for u in s_))) if v > s_[-1]]
    rel = {k: [s_ for s_ in v if inner[list(s_)].any()] for k, v in simp.items()}
    pos = {k: {s_: i for i, s_ in enumerate(v)} for k, v in rel.items()}
    rank = {}
    for k in range(1, maxdim + 2):
        piv = {}
        for s_ in rel[k]:
            x = 0
            for j in range(len(s_)):
                f = s_[:j] + s_[j + 1:]
                if f in pos[k - 1]:
                    x |= 1 << pos[k - 1][f]
            while x and (x.bit_length() - 1) in piv:
                x ^= piv[x.bit_length() - 1]
            if x:
                piv[x.bit_length() - 1] = x
        rank[k] = len(piv)
    return [len(rel[k]) - rank.get(k, 0) - rank.get(k + 1, 0) for k in range(maxdim + 1)]


oko = True
for X_o, r_o in ((samples.branches(150, arms=3, seed=2), 0.25), (samples.plane_line(260, seed=2), 0.5)):   # small balls
    cs_o = np.r_[np.argmin(np.linalg.norm(X_o, axis=1)), rng_l.choice(len(X_o), 4, replace=False)]
    lo_ = hettda.local_homology(X=X_o, r=r_o, eps=0.6 * r_o, centers=cs_o, maxdim=2, keep_diagrams=True, prune=False)
    tr_ = cKDTree(X_o)
    for t_i, c_o in enumerate(cs_o):
        idx_o = np.array(sorted(tr_.query_ball_point(X_o[c_o], lo_.s)))
        dc_o = np.linalg.norm(X_o[idx_o] - X_o[c_o], axis=1)
        for tt in (0.1 * r_o, 0.25 * r_o, 0.4 * r_o, 0.55 * r_o):
            got = [int(((d[:, 0] <= tt) & (d[:, 1] > tt)).sum()) for d in lo_.dgms[t_i]]
            oko &= got == rel_betti(X_o[idx_o], dc_o, r_o, tt, 2)
check("local: cone filtration = relative homology H_*(VR_t(B), VR_t(A)) (independent rank count, 4 scales x 5 points x 2 shapes)", oko)


def dg_same(a, b):
    return all(len(x) == len(y) and np.array_equal(np.isinf(np.sort(x, 0)), np.isinf(np.sort(y, 0)))
               and np.allclose(np.sort(x, 0)[np.isfinite(np.sort(x, 0))], np.sort(y, 0)[np.isfinite(np.sort(y, 0))])
               for x, y in zip(a, b))


X_e = samples.plane_line(1500, seed=4)
cs_e = rng_l.choice(1500, 12, replace=False)
e1 = hettda.local_homology(X=X_e, centers=cs_e, maxdim=2, keep_diagrams=True, threads=2)
e2 = hettda.local_homology(X=X_e, centers=cs_e, maxdim=2, keep_diagrams=True, threads=1, prune=False, s=2.6 * e1.r)
e3 = hettda.local_homology(D=squareform(pdist(X_e)), r=e1.r, centers=cs_e, maxdim=2, keep_diagrams=True)
e4 = hettda.local_homology(X=X_e, maxdim=2, keep_diagrams=True)
check("local: same diagrams pruned or not, larger outer radius (excision), distance matrix, all-points graph, 1 or 2 threads",
      all(dg_same(e1.dgms[t], e2.dgms[t]) and dg_same(e1.dgms[t], e3.dgms[t]) and dg_same(e1.dgms[t], e4.dgms[c])
          for t, c in enumerate(cs_e)))
r_lr = hettda.analyze(samples.branches(2000, arms=3), maxdim=1, subsample="maxmin", subsample_size=1200)
l_r = hettda.local_homology(r_lr, centers=10)
check("local: from an analyze() result (subsampled points), with the original row numbers",
      len(l_r.centers) == 10 and l_r.index is not None and (l_r.index == r_lr.index[l_r.centers]).all(), l_r.counts())

# ---- Steenrod square Sq^k : H^n -> H^(n+k): 베티수와 cup이 같아도 갈리는 공간들
from hettda.cupbar.flagk import FlagK  # noqa: E402
from hettda.cupbar.steenrod import sq_terms, steenrod_persistence  # noqa: E402

r_kb = hettda.analyze(samples.klein_bottle(1000), maxdim=2, keep_edges=True)
r_to = hettda.analyze(samples.torus(1000), maxdim=2, keep_edges=True)
check("steenrod: torus and Klein bottle have the same long bars (H1: 2, H2: 1) and one long cup bar each",
      long_bars(r_kb.dgms[1], 0.5) == 2 and long_bars(r_to.dgms[1], 0.5) == 2 and long_bars(r_kb.dgms[2], 0.25) == 1
      and long_bars(r_to.dgms[2], 0.25) == 1 and long_bars(hettda.cup_products(r_kb)["cup"], 0.3) == 1
      and long_bars(hettda.cup_products(r_to)["cup"], 0.3) == 1)
s_kb, s_to = hettda.steenrod_squares(r_kb), hettda.steenrod_squares(r_to)
check("steenrod: Sq^1 on H^1 (a -> a u a) has one long bar for the Klein bottle, none for the torus",
      long_bars(s_kb["sq"], 0.3) == 1 and len(s_to["sq"]) == 0 and s_kb["sq_source"][0][1] - s_kb["sq_source"][0][0] > 1,
      f"Klein {np.round(s_kb['sq'][:2], 3).tolist()} ({s_kb['t']:.2f}s), torus {np.round(s_to['sq'][:2], 3).tolist()}")
check("steenrod: the H^1 barcode it uses equals res.dgms[1]",
      np.allclose(np.sort(s_kb["hn"], 0), np.sort(r_kb.dgms[1][r_kb.dgms[1][:, 1] > r_kb.dgms[1][:, 0]], 0)))
okf = True
fl = {}
for name, E, n_, want in (("RP2", samples.rp2_flag(0), 1, 1), ("SRP2", samples.rp2_flag(1), 2, 1),
                          ("S2RP2", samples.rp2_flag(2), 3, 1), ("S2 v S3", samples.s2_wedge_s3_flag(), 2, 0)):
    r_ = hettda.analyze(E, kind="graph", graph_mode="flag", maxdim=n_ + 1)
    sq_ = hettda.steenrod_squares(r_, k=1, n=n_)
    fl[name] = [int(np.isinf(d[:, 1]).sum()) for d in r_.dgms]
    okf &= int(np.isinf(sq_["sq"][:, 1]).sum()) == want and len(sq_["sq"]) == want
check("steenrod: Sq^1 on H^1 of RP2, on H^2 of its suspension, on H^3 of the double suspension are nonzero; on H^2 of "
      "S2 v S3 (same Betti numbers as SRP2) it is zero", okf and fl["SRP2"] == fl["S2 v S3"], fl)
check("steenrod: the cochain formula is Alexander-Whitney for k = n and the usual cup-1 for Sq^1 on H^2",
      sq_terms(2, 2) == [((3, 4), (0, 1))] and sorted(sq_terms(2, 1)) == [((1,), (3,)), ((2,), (0,))])


def f2_rank_add(piv, x):
    while x:
        h = x.bit_length() - 1
        if h not in piv:
            piv[h] = x
            return True
        x ^= piv[h]
    return False


def sq_rank_dense(F, t, n_, k_):
    """rank of Sq^k on H^n(K_t) in H^(n+k)(K_t) by dense F2 algebra, the formula on reversed vertex orders"""
    N_ = n_ + k_
    S_ = [[tuple(int(x) for x in s_) for s_ in F.S[d][F.v[d] <= t]] for d in range(N_ + 1)]
    P_ = [{s_: i for i, s_ in enumerate(S_[d])} for d in range(N_ + 1)]

    def cob(d, x):
        out = 0
        for j, s_ in enumerate(S_[d + 1]):
            par = 0
            for i in range(len(s_)):
                par ^= (x >> P_[d][s_[:i] + s_[i + 1:]]) & 1
            out |= par << j
        return out
    B = {}
    for i in range(len(S_[n_ - 1])):
        f2_rank_add(B, cob(n_ - 1, 1 << i))
    piv, Z = {}, []
    for i in range(len(S_[n_])):
        img, pre = cob(n_, 1 << i), 1 << i
        while img and (img.bit_length() - 1) in piv:
            a_, b_ = piv[img.bit_length() - 1]
            img, pre = img ^ a_, pre ^ b_
        if img:
            piv[img.bit_length() - 1] = (img, pre)
        else:
            Z.append(pre)
    H = [z for z in Z if f2_rank_add(B, z)]
    BN = {}
    for i in range(len(S_[N_ - 1])):
        f2_rank_add(BN, cob(N_ - 1, 1 << i))
    r0 = len(BN)
    for z in H:
        x = 0
        for j, s_ in enumerate(S_[N_]):
            o = s_[::-1]
            v_ = 0
            for U0, U1 in sq_terms(n_, k_):
                a_ = tuple(sorted(o[i] for i in range(N_ + 1) if i not in U0))
                b_ = tuple(sorted(o[i] for i in range(N_ + 1) if i not in U1))
                v_ ^= ((z >> P_[n_][a_]) & 1) & ((z >> P_[n_][b_]) & 1)
            x |= v_ << j
        f2_rank_add(BN, x)
    return len(BN) - r0


def coned(E, cone_at, seed):
    """copies of the flag complex E entering over (0.5, 1], copy i coned off at cone_at[i]"""
    rg = np.random.default_rng(seed)
    nv0 = int(E.max()) + 1
    rows = []
    for i, tc in enumerate(cone_at):
        b0 = i * (nv0 + 1)
        rows += [(b0 + a, b0 + b, 0.5 + 0.5 * rg.random()) for a, b in E.tolist()]
        rows += [(b0 + v, b0 + nv0, tc + 0.01 * rg.random()) for v in range(nv0)]
        if i:
            rows.append((0, b0, 0.3))
    A = np.array(rows)
    return (len(cone_at) * (nv0 + 1), A[:, 0].astype(np.int64), A[:, 1].astype(np.int64), A[:, 2])


oko = True
for E, n_, cones in ((samples.rp2_flag(0), 1, (2.0, 3.0)), (samples.rp2_flag(1), 2, (2.0,))):
    nv_, r_, c_, w_ = coned(E, cones, 3)
    sp = steenrod_persistence(edges=(r_, c_, w_), n_vertices=nv_, k=1, n=n_)
    F_ = FlagK(nv_, r_, c_, w_, top=n_ + 1)
    ends = sp.sq[np.isfinite(sp.sq)]
    for t in np.unique(np.r_[np.quantile(w_, np.linspace(0, 1, 12)), ends, ends - 1e-9]):
        oko &= sq_rank_dense(F_, t, n_, 1) == int(((sp.sq[:, 0] <= t) & (sp.sq[:, 1] > t)).sum())
    oko &= len(sp.sq) == len(cones) and np.allclose(np.sort(sp.sq[:, 1]), np.sort(cones), atol=0.011)
check("steenrod: barcode = rank of Sq^1 on H^n(K_t) by dense F2 algebra (formula on reversed vertex orders) at every "
      "step; copies of RP2 / SRP2 coned off at different times give bars dying there", oko)
X_k = samples.klein_bottle(260, seed=1)
r_k2 = hettda.analyze(X_k, maxdim=2, threshold=1.57)
a_ = hettda.steenrod_squares(r_k2, trim=False)
b_ = hettda.steenrod_squares(r_k2)
check("steenrod: HET-trimmed filtration gives the same Sq^1 barcode (H0..H2 preserved, Sq natural)",
      len(a_["sq"]) >= 1 and np.allclose(a_["sq"], b_["sq"]), f"{a_['simplices']} -> {b_['simplices']}, {np.round(b_['sq'], 3).tolist()}")

# ---- cup-length (k겹 곱), 삼중 Massey 곱, w1 (방향성), C++ 코경계 축약
import hettda.cupbar.flagk as fk  # noqa: E402
from hettda.cupbar.massey import massey_persistence  # noqa: E402

cl_t3 = hettda.cup_length(hettda.analyze(samples.torus3_flag(4), kind="graph", graph_mode="flag", maxdim=3), maxdeg=3)
cl_t2 = hettda.cup_length(r_to, maxdeg=2)
cl_w = hettda.cup_length(r_w, maxdeg=2)
check("cup-length: 3-torus (flag) 3, torus 2, S2 v S1 v S1 1", cl_t3["max"] == 3 and cl_t2["max"] == 2 and cl_w["max"] == 1,
      (cl_t3["max"], cl_t2["max"], cl_w["max"]))
check("cup-length: the degree-2 products are the cup module's barcode",
      np.allclose(np.sort(cl_t2["images"][2][2], 0), np.sort(hettda.cup_products(r_to)["cup"], 0)))
r_so3 = hettda.analyze(samples.so3(800), maxdim=3, threshold=2.3)
cl_so3 = hettda.cup_length(r_so3, maxdeg=3)
check("cup-length: SO(3) = RP^3 has x^3 != 0: cl = 3 at large scales, 2 once x^2 lives, 1 below",
      cl_so3["max"] == 3 and cl_so3["cup_length"](1.8, 2.2) == 3 and cl_so3["cup_length"](1.2) == 2
      and cl_so3["cup_length"](0.7) == 1, f"{cl_so3['t']:.2f}s, simplices {cl_so3['simplices']}")
mw = {w_: hettda.massey_products(hettda.analyze(samples.word_complex_flag(w_), kind="graph", graph_mode="flag", maxdim=2))
      for w_ in ("[[x,y],z]", "[x,y]", "S2")}
check("massey: disk on [[x,y],z]: no cup bar, one Massey bar; on [x,y]: a cup bar, no Massey bar; S2 wedge: neither "
      "(all three have Betti numbers (1, 3, 1))",
      len(mw["[[x,y],z]"]["cup"]) == 0 and len(mw["[[x,y],z]"]["massey"]) == 1 and len(mw["[x,y]"]["cup"]) == 1
      and len(mw["[x,y]"]["massey"]) == 0 and len(mw["S2"]["cup"]) == 0 and len(mw["S2"]["massey"]) == 0)


def coned_words(cones, seed):
    """copies of the [[x,y],z] complex entering in vertex order over (0.5, 1], copy i coned off at cones[i]"""
    E = samples.word_complex_flag("[[x,y],z]")
    nv0 = int(E.max()) + 1
    rg = np.random.default_rng(seed)
    rows, base = [], 0
    for k_, tc in enumerate(cones):
        f = rg.permutation(nv0) / nv0
        rows += [(base + a, base + b, 0.5 + 0.5 * max(f[a], f[b]) + 0.001 * rg.random()) for a, b in E.tolist()]
        rows += [(base + v, base + nv0, tc + 0.01 * rg.random()) for v in range(nv0)]
        if k_:
            rows.append((0, base, 0.4))
        base += nv0 + 1
    A = np.array(rows)
    return base, A[:, 0].astype(np.int64), A[:, 1].astype(np.int64), A[:, 2]


nv_m, r_m, c_m, w_m = coned_words((2.0, 3.0), 1)
mp_ = massey_persistence((r_m, c_m, w_m), nv_m, max_alive=60)
check("massey: two copies coned off at 2 and 3 give two Massey bars dying there (bars checked against dense F2 algebra "
      "at every step in the development tests)", len(mp_.massey) == 2 and np.allclose(np.sort(mp_.massey[:, 1]), [2, 3], atol=0.011),
      np.round(mp_.massey, 3).tolist())
o_m = hettda.orientability(X=samples.mobius(1200), threshold=0.6)
o_c = hettda.orientability(X=samples.cylinder(1200), threshold=0.6)
o_k = hettda.orientability(r_kb)
o_t = hettda.orientability(r_to)
check("orientability: Mobius band and Klein bottle have w1 != 0 (with the orientation-reversing loop), the cylinder and "
      "torus do not", o_m["w1"] is not None and o_k["w1"] is not None and o_c["orientable"] is True and o_t["orientable"] is True
      and o_m["dim"] == 2 and len(o_m["cycle"]) > 10,
      f"Mobius w1 from {o_m['w1'][0]:.3g}, Klein from {o_k['w1'][0]:.3g}" if o_m["w1"] and o_k["w1"] else "")
rng_x = np.random.default_rng(0)
X_x = np.r_[np.c_[rng_x.uniform(-1, 1, (1500, 2)), np.zeros(1500)], np.c_[np.zeros(1500), rng_x.uniform(-1, 1, (1500, 2))]]
o_x = hettda.orientability(X=X_x, d=2, threshold=0.3)
check("orientability: two crossing planes (a singular line) give None, not 'orientable': the frames disagree before the "
      "graph is connected", o_x["orientable"] is None and o_x["w1"] is None and o_x["valid_until"] < o_x["connected_at"],
      f"first bad triangle {o_x['valid_until']:.3g}, connected at {o_x['connected_at']:.3g}")
from hettda import structure  # noqa: E402
r_pl = hettda.analyze(samples.plane_line(), maxdim=1)
st_ = [structure.run(r_kb, "steenrod", {"k": 1, "n": 1}), structure.run(r_to, "cuplength", {}),
       structure.run(r_kb, "orientation", {}), structure.run(r_pl, "local", {"centers": 80})]
c_pl = {str(k): int(v) for k, v in hettda.local_homology(res=r_pl, centers=80).counts().items()}
check("web app summaries (hettda.structure) are plain JSON and match the library: Klein Sq^1 bar, torus cup-length 2 "
      "with its map, Klein w1, local types of the plane pierced by a line",
      bool(json.dumps(st_, allow_nan=False)) and len(st_[0]["bars"]) == len(s_kb["sq"]) and st_[1]["max"] == 2
      and st_[1]["cl"] is not None and max(map(max, st_[1]["cl"])) == 2 and st_[2]["w1"] is not None
      and st_[3]["counts"] == c_pl and c_pl.get("2", 0) > 0 and len(st_[3]["types"]) == 80, st_[3]["counts"])
lib_ = fk._clib()
if lib_ is not None:
    u_, v_, w_ = hetpy.edges_points(np.ascontiguousarray(samples.klein_bottle(400), float), 1.4)
    F_ = fk.FlagK(400, np.minimum(u_, v_), np.maximum(u_, v_), np.asarray(w_, float), top=3)
    fk._C = False
    A_ = fk.persistent_cohomology_k(F_, upto=2)
    fk._C = None
    B_ = fk.persistent_cohomology_k(F_, upto=2)
    okc = True
    for d_ in (1, 2):
        okc &= sorted((b.birth_simplex, b.death_simplex) for b in A_[d_].bars if b.death > b.birth) == \
            sorted((b.birth_simplex, b.death_simplex) for b in B_[d_].bars)
        for p_, k_ in A_[d_].owner.items():
            okc &= B_[d_].owner.get(p_) == k_ and np.array_equal(np.asarray(A_[d_].reduced[p_]), np.asarray(B_[d_].reduced[p_])) \
                and np.array_equal(np.asarray(A_[d_].records[k_]), np.asarray(B_[d_].records[k_]))
    check("cochain engine: the C++ coboundary reduction (het/coch.cpp) = the Python one (pairs, reduced columns, records)",
          okc, f"simplices {[F_.count(d) for d in range(4)]}")
else:
    check("cochain engine: het/coch.cpp is in libhetcyc", False, "rebuild with ./build.sh")

# ---- 유의성
_, raw, prm = samples.make("circle")
prep = pipeline.prepare(raw, prm)
res = pipeline.run_ph(prep)
band = significance.bootstrap_band(prep, res, B=15)
check("bootstrap: the circle's H1 bar is the only significant one", int(band["significant"][1].sum()) == 1 and bool(band["significant"][1][0]))

# ---- 파일 읽기
raw = tio.load_any(b"x,y\n1,2\n3,4\n5,6\n", "a.csv")
check("csv with header", raw["kind"] == "points" and raw["A"].shape == (3, 2) and raw["cols"] == ["x", "y"])
raw = tio.load_any(b"0 1 2\n1 0 1\n2 1 0\n", "d.txt")
check("square symmetric -> distance", raw["kind"] == "distance")
raw = tio.load_any(b"1\n2\n3\n4\n", "s.txt")
check("one column -> time series", raw["kind"] == "timeseries")
raw = tio.load_any(b"source,target,weight\na,b,1.5\nb,c,2\nc,a,0.5\na,b,1.0\n", "edges.csv")
check("edge list with labels and duplicates", raw["kind"] == "graph" and raw["n"] == 3 and len(raw["u"]) == 3 and raw["w"].min() == 0.5 and 1.0 in raw["w"])
try:
    tio.load_any(b"a,b\nfoo,bar\n", "bad.csv")
    check("non-numeric file is refused", False)
except ValueError:
    check("non-numeric file is refused", True)

# ---- 웹 API
import subprocess  # noqa: E402
port = 8791
env = dict(os.environ, PYTHONPATH=ROOT)
srv = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "hettda", "serve", "--no-browser", "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.PIPE)
line = srv.stdout.readline().decode()
base = line.split()[1].rstrip("/")


def call(path, data=None, raw=False):
    req = urllib.request.Request(base + path, data=data if raw or data is None else json.dumps(data).encode(),
                                 headers={} if raw or data is None else {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as f:
        body = f.read()
    return body if path.startswith("/api/export") or not path.startswith("/api") else json.loads(body)


def wait(i, key="status"):
    for _ in range(600):
        d = call(f"/api/dataset?id={i}")
        if d[key] != "running":
            return d
        time.sleep(0.1)
    return d


try:
    check("api: page and static files", b"HET TDA" in call("/") and b"use strict" in call("/static/app.js"))
    with open(os.path.join(ROOT, "examples", "torus.csv"), "rb") as f:
        m = call("/api/upload?name=torus.csv", f.read(), raw=True)
    check("api: upload", m["kind"] == "points" and m["n"] == 1500)
    call("/api/run", {"id": m["id"], "params": {"maxdim": 2}})
    d = wait(m["id"])
    check("api: run", d["status"] == "done" and len(d["result"]["dgms"]) == 3 and d["result"]["view"]["dims"] == 3, d.get("error"))
    c = call(f"/api/cycle?id={m['id']}&bar=0")
    check("api: cycle", c["kind"] in ("loop", "chain") and len(c["edges"]) > 10)
    c = call(f"/api/cycle?id={m['id']}&dim=2&bar=0")
    check("api: cycle in degree 2", c["dim"] == 2 and len(c["simplices"]) > 500 and len(c["simplices"][0]) == 3)
    c = call(f"/api/cycle?id={m['id']}&dim=0&bar=3")
    check("api: cycle in degree 0", c["kind"] == "component" and len(c["vertices"]) >= 1)
    v = call(f"/api/vector?id={m['id']}&dim=1&res=12")
    check("api: vector", len(v["image"]) == 12 and len(v["landscape"]) == 5)
    check("api: exports", all(len(call(f"/api/export?id={m['id']}&what={w_}")) > 100 for w_ in ("diagram", "features", "betti", "json")))
    dc = call(f"/api/export?id={m['id']}&what=diagram").decode().splitlines()
    check("api: diagram csv is plain numbers", dc[0].startswith("dim,birth,death") and all(float(x) >= 0 for x in dc[1].split(",")) and "np." not in "".join(dc[:50]))
    call("/api/significance", {"id": m["id"], "B": 5})
    d = wait(m["id"], "sig_status")
    check("api: significance", d["sig_status"] == "done" and len(d["result"]["sig"]["c"]) == 3, d.get("sig_error"))
    call("/api/structure", {"id": m["id"], "tool": "cup", "opts": {}})
    d = wait(m["id"], "st_status")
    check("api: structure tool (cup product of the torus)", d["st_status"] == "done" and len(d["result"]["structure"]["cup"]["bars"]) >= 1,
          d.get("st_error"))
    s2 = call("/api/sample", {"name": "circle"})
    call("/api/run", {"id": s2["id"], "params": {"maxdim": 2}})
    wait(s2["id"])
    cm = call("/api/compare", {"ids": [m["id"], s2["id"]], "metric": "bottleneck"})
    check("api: compare", len(cm["dims"]) == 3 and cm["dims"][1]["matrix"][0][1] > 0.1)
    # 취소: 오래 걸리는 계산을 시작하고 끊는다
    big = np.random.default_rng(0).normal(size=(2500, 8))
    import io as _io  # noqa: E402
    bio = _io.BytesIO()
    np.save(bio, big)
    m3 = call("/api/upload?name=big.npy", bio.getvalue(), raw=True)
    call("/api/run", {"id": m3["id"], "params": {"maxdim": 3, "subsample": "none"}})
    time.sleep(1.0)
    call("/api/cancel", {"id": m3["id"]})
    d = wait(m3["id"])
    check("api: cancel", d["status"] == "new" and d["error"] is None, (d["status"], d["error"]))
    try:
        call("/api/run", {"id": m3["id"], "params": {"maxdim": 1, "threshold": -1}})
        check("api: bad parameter is refused", False)
    except urllib.error.HTTPError as e:
        check("api: bad parameter is refused", e.code == 400 and "0보다" in json.loads(e.read())["error"])
    req = urllib.request.Request(base + "/api/state", headers={"Origin": "http://evil.example"})
    try:
        urllib.request.urlopen(req)
        check("api: other origins are refused", False)
    except urllib.error.HTTPError as e:
        check("api: other origins are refused", e.code == 403)
finally:
    srv.terminate()

print("\n" + ("ALL OK" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
