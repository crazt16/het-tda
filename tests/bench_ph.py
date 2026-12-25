"""Compare two HET libraries on identical inputs, checking complete interval multisets.

python tests/bench_ph.py --baseline old.dll --candidate new.dll --repeat 5
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hettda import samples  # noqa: E402
import hetph  # noqa: E402
import hetpy  # noqa: E402


def cases():
    rng = np.random.default_rng(39)
    torus = samples.torus(1500)
    cube = rng.random((2200, 3))
    for k in (0, 1, 2):
        yield f"torus1500-H{k}", dict(X=torus, maxdim=k)
        yield f"cube2200-H{k}", dict(X=cube, maxdim=k)
    yield "circle1300-H2", dict(X=samples.circle(1300), maxdim=2)
    yield "klein1400-H2", dict(X=samples.klein_bottle(1400), maxdim=2)
    yield "sparse13000-H2", dict(X=rng.random((13000, 3)), threshold=0.12, maxdim=2)
    yield "distance1500-H2", dict(D=pdist(torus), maxdim=2)
    yield "sphere500-H3", dict(X=samples.sphere(500), maxdim=3, threshold=0.75)
    yield "circle300-H1", dict(X=samples.circle(300), maxdim=1)
    yield "local75-H1", dict(D=pdist(cube[:75]), maxdim=1)
    # Tied values from unweighted shortest paths and rounded distances.
    i, j = np.triu_indices(180, 1)
    yield "ring180-H1", dict(D=np.minimum(j - i, 180 - (j - i)), maxdim=1)
    yield "rounded400-H1", dict(D=np.round(pdist(cube[:400]), 1), maxdim=1)


def filter_cases():
    """Include both a light spanning tree and inputs that need the fallback."""
    rng = np.random.default_rng(57)
    x = rng.random((1800, 3))
    for k in (0, 1):
        yield f"dist1800-H{k}", dict(D=pdist(x), maxdim=k)
    x[900:, 0] += 5.
    yield "clusters1800-H0", dict(X=x, maxdim=0)
    yield "disconnected1800-H0", dict(D=pdist(x), maxdim=0, threshold=1.8)
    yield "raw220-H2", dict(X=rng.random((220, 3)), threshold=.36, trim=False, maxdim=2)
    yield "grid900-H2", dict(X=np.indices((30, 30)).reshape(2, -1).T, threshold=4., maxdim=2)


def canonical(diagrams):
    return [d[np.lexsort((d[:, 1], d[:, 0]))] for d in diagrams]


def compare(args):
    libs = []
    for path in (args.baseline, args.candidate):
        # Both libraries have the same v55 ABI. Keep both handles alive, then
        # alternate them outside the timed region without reloading any code.
        hetpy._lib = None
        libs.append(hetpy.load(str(path.resolve())))
    for name, kwargs in (filter_cases() if args.filters else cases()):
        if args.only and name not in args.only:
            continue
        ref = None
        times = [[], []]
        for rep in range(args.repeat + 1):
            for k in ((0, 1) if rep % 2 == 0 else (1, 0)):
                hetpy._lib = libs[k]
                info = {}
                start = perf_counter()
                ds = hetph.vr_persistence(**kwargs, threads=args.threads, info=info)
                elapsed = (perf_counter() - start) * 1000
                if rep:
                    times[k].append(elapsed)
                result = canonical(ds)
                if ref is None:
                    ref = result
                    edges = info["edges"]
                if len(result) != len(ref) or info["edges"] != edges:
                    raise AssertionError(name)
                for expected, actual in zip(ref, result):
                    np.testing.assert_array_equal(actual, expected, err_msg=name)
        old, new = map(median, times)
        print(json.dumps(dict(case=name, edges=edges, bars=list(map(len, ref)),
                              threads=args.threads, baseline_ms=old, candidate_ms=new,
                              speedup=old / new, runs_ms=times)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--filters", action="store_true", help="Run the extra filtering and fallback cases")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    compare(args)
