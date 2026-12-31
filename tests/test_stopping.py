"""Run standalone with the same Python and native libraries as tests/test_hettda.py."""

import csv
import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hettda as h
from hettda import samples, structure
from hettda.__main__ import main
from hettda.overlap import lag_bars
from hettda.stopping.spectral import decide


def invalid(f, *args, **kw):
    try:
        f(*args, **kw)
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {f.__name__}")


def graph(n, edges):
    a = np.asarray(edges, float).reshape(-1, 3)
    return {"kind": "graph", "n": n, "u": a[:, 0].astype(np.int32), "v": a[:, 1].astype(np.int32), "w": a[:, 2]}


def flag(data, k, how="auto", **kw):
    return h.analyze(data, kind="graph", graph_mode="flag", maxdim=k, threads=1, early_stop=how, **kw)


def diagrams(r):
    return [sorted(map(tuple, x)) for x in r.dgms]


def test_strict():
    # The join of five pairs is S^4. At equality it still has an H4 class.
    D = samples.six_parts((2,) * 5)
    g = h.Graph.from_distances(D)
    for method in ("abm", "lew"):
        invalid(h.plan_stop, g, 4, method=method, coefficients="Z")
        invalid(h.plan_stop, g, 4, method=method, coefficients="F2")
        cut = h.plan_stop(g, 4, method=method, coefficients="Q")
        assert cut.radius == 2 and cut.earliest
        assert h.rational_persistence(D, kind="distance", maxdim=4, early_stop=method)["bars"][4] == [
            (1.0, 2.0)
        ]
    r = h.analyze(D, kind="distance", maxdim=4, early_stop="auto", threads=1)
    assert diagrams(r)[4] == [(1.0, 2.0)]
    invalid(h.torsion, r, early_stop="lew")
    invalid(h.analyze, D, kind="distance", early_stop="abm")
    invalid(h.torsion, r, max_simplices=-1)
    invalid(h.rational_persistence, r, early_stop="none", trim=False, max_simplices=4)
    invalid(h.torsion, r, early_stop="none", trim=False, max_simplices=4)
    invalid(h.Graph, (2, [(0, 1, 1), (1, 0, 2)]))
    # A false floating proposal cannot authorize a cut.
    C = np.zeros((70, 70), bool)
    ids = np.arange(70)
    for j in range(1, 5):
        C[ids, (ids + j) % 70] = C[(ids + j) % 70, ids] = True
    with patch("numpy.linalg.eigh", return_value=(np.zeros(70), np.eye(70))):
        assert decide(C, 5, "abm").status != 1


def test_scale():
    # Do not ever materialize the full clique complex of this example.
    _, raw, params = samples.make("early_h4")
    r = h.analyze(raw, **params, threads=1)
    assert diagrams(r)[4] == [(1, 1.5)] and r.threshold == 2
    assert r.info["early_stop"]["prefix_edges"] == 40
    assert np.isinf(r.dgms[0][:, 1]).sum() == 1 and len(r.dgms[0]) == 1000
    for rule in ("abm", "lew"):
        q = h.rational_persistence(r, early_stop=rule, max_simplices=300, threads=1)
        assert q["early_stop"]["radius"] == 1.5 and q["early_stop"]["input_edges"] == 499500
        assert q["bars"][4] == [(1, 1.5)] and q["simplices"] == 232
    z = h.torsion(r, max_simplices=300, threads=1)
    assert z["early_stop"]["scope"] == "all" and z["free"]
    assert z["simplices"] == 232
    # At equality λ₂=800, ABM may only stop at 2. Ask for a plan only.
    eq = h.Graph.from_distances(samples.six_parts((200,) * 5))
    assert h.plan_stop(eq, 4, coefficients="R", method="abm").radius == 2


def test_ties():
    for t in (0.0, 1.0):
        K = graph(5, [(u, v, t) for u, v in combinations(range(5), 2)])
        r = flag(K, 3)
        assert diagrams(r) == diagrams(flag(K, 3, "none"))
        assert r.info["early_stop"]["prefix_edges"] == 0
        assert diagrams(r)[0] == ([(0.0, t)] * 4 if t else []) + [(0.0, math.inf)]
    square = graph(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, 2)])
    r = flag(square, 2, threshold=1)
    assert diagrams(r)[1] == [(1, math.inf)]
    assert h.rational_persistence(r)["bars"][1] == [(1, math.inf)]
    reuse = flag(square, 2, keep_edges=True)
    assert reuse.info["early_stop"]["radius"] is None and diagrams(reuse)[1] == [(1, 2)]
    assert diagrams(flag(graph(3, []), 2))[0] == [(0.0, math.inf)] * 3
    # An arbitrary one-time collapse is insufficient: a path becomes a cycle.
    path = graph(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 2), (0, 2, 3)])
    for how in ("auto", "best", "dismantle", "radial"):
        assert diagrams(flag(path, 1, how))[1] == [(2.0, 3.0)]


def test_auto():
    from scipy.spatial.distance import pdist, squareform

    x = np.random.default_rng(116).normal(size=(100, 3))
    D = squareform(pdist(x))
    a = h.analyze(D, kind="distance", maxdim=2, threads=1)
    b = h.analyze(D, kind="distance", maxdim=2, threads=1, early_stop="cone")
    assert a.info["early_stop"]["evidence"] == "auto-skip"
    assert b.info["early_stop"]["radius"] is not None
    assert diagrams(a) == diagrams(b)
    D = samples.six_parts((10,) * 6)
    assert h.analyze(D, kind="distance", maxdim=2, threads=1).info["early_stop"]["radius"] == 1.5


def test_random():
    rng = np.random.default_rng(2331)
    for n in range(4, 12):
        u, v = np.triu_indices(n, 1)
        for trial in range(6):
            w = rng.integers(0, 6, size=len(u)) if trial % 2 else rng.random(len(u))
            a = np.column_stack((u, v, w))
            rng.shuffle(a)
            k = 1 + trial % 3
            full = flag(a, k, "none")
            q = h.rational_persistence(full, early_stop="none", trim=False)["bars"]
            z = h.torsion(full, early_stop="none", trim=False)
            method = ("auto", "best", "radial", "cone", "universal", "dismantle")[trial]
            r = flag(a, k, method)
            assert diagrams(r) == diagrams(full)
            qs = h.rational_persistence(r, early_stop=("lew", "abm")[trial % 2], trim=False)
            assert qs["bars"] == q
            zs = h.torsion(r, trim=False)
            for key in ("intervals", "relative", "free", "unsure"):
                assert zs[key] == z[key], (key, n, trial)


def test_h6_and_relative():
    K = graph(11, [(i, j, 1) for i, j in combinations(range(11), 2)])
    q = h.rational_persistence(K, maxdim=6, graph_mode="flag", early_stop="none", trim=False)
    assert not any(q["bars"].values())
    # Torsion in H1 dies at 5, yet the cone creates relative H2 torsion at 6.
    n, E = samples.circles_and_discs([1, 2], [(3, [1, 4]), (4, [0, -2]), (5, [0, 1])])
    r = flag(graph(n + 1, E + [(i, n, 6) for i in range(n)]), 2)
    for how in ("none", "cone", "auto"):
        z = h.torsion(r, early_stop=how, trim=False, exact=True)
        assert not z["intervals"][2] and z["relative"][2] == [(6, math.inf)]
        assert not z["free"]


def test_overlap():
    for k, p in ((1, 2), (2, 3), (4, 5)):
        results = []
        for same in (True, False):
            r = flag(samples.overlap_graph(same, p, k), k)
            z = h.torsion(r, threads=1)
            results.append(z)
            expected = [(3 if same else 4, 5), (4, 5)]
            assert z["early_stop"]["radius"] == 5
            assert h.torsion_overlap(z, k, p, 2, 1) == expected
            assert h.torsion_overlap(z, k, 7, 2, 1) == []
            assert h.torsion_overlap(z, k, p, 2, 1, end=4) == ([(3, 4)] if same else [])
            full = h.torsion(r, early_stop="none", trim=False)
            assert full["intervals"] == z["intervals"] and full["relative"] == z["relative"]
            assert h.torsion_overlap(full, k, p, 2, 1) == expected
        assert results[0]["intervals"] == results[1]["intervals"]
        assert results[0]["classes"] == results[1]["classes"]
    steps = [(0.1, [4], [[]]), (0.5, [], [])]
    assert lag_bars(steps, 2, 0.2, 0.1) == [(Fraction(3, 10), Fraction(1, 2))]
    assert lag_bars(steps, 2, 0, 0, end=0.2) == [(Fraction(1, 10), Fraction(1, 5))]
    invalid(lag_bars, steps, 4, 2, 1)
    invalid(lag_bars, steps, 2, 1, 2)


def test_tools():
    _, raw, params = samples.make("overlap_y")
    assert raw["w"] is not None
    r = h.analyze(raw, **params, threads=1)
    x = structure.run(r, "torsion", dict(prime="5", long_lag="2", short_lag="1"))
    assert x["dims"][3]["overlap"] == [[4, 5], [4, 5]]
    json.dumps(x, allow_nan=False)
    q = structure.run(r, "rational", dict(rule="abm"))
    assert q["maxdim"] == 4
    json.dumps(q, allow_nan=False)
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "example.csv"
        np.savetxt(f, samples.overlap_graph(True, 2, 1), delimiter=",", fmt=["%d", "%d", "%.6g"])
        args = ["run", str(f), "--kind", "graph", "--graph-mode", "flag", "--threads", "1", "--out", tmp]
        assert main(args + ["--overlap", "2", "2", "1"]) == 0
        with (Path(tmp) / "torsion_overlap.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert [row["birth_exact"] for row in rows] == ["3", "4"]
        assert main(args + ["--plan", "--rational", "--early-stop", "abm"]) == 0
        assert json.loads((Path(tmp) / "plan.json").read_text(encoding="utf-8"))["plan_only"]
        assert main(args + ["--rational"]) == 0
        assert (Path(tmp) / "rational.csv").is_file()


if __name__ == "__main__":
    for test in (
        test_strict,
        test_scale,
        test_ties,
        test_auto,
        test_random,
        test_h6_and_relative,
        test_overlap,
        test_tools,
    ):
        test()
        print("ok  ", test.__name__, flush=True)
