"""Reproduce the examples in docs/stopping-and-overlap.md.

Pass --out NEW_FOLDER to save the three inputs for the CLI. This option
requires a new folder to avoid replacing existing data.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hettda as h
from hettda import samples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    dest = ap.parse_args().out
    if dest:
        dest.mkdir(parents=True)
    D = samples.six_parts()
    q = h.rational_persistence(D, kind="distance", maxdim=4, early_stop="abm", subsample="none")
    print("ABM", q["early_stop"], "simplices", q["simplices"], "H4(Q)", q["bars"][4])
    assert q["bars"][4] == [(1, 1.5)]
    if dest:
        np.savetxt(dest / "D.csv", D, delimiter=",", fmt="%.8g")

    same_summary = []
    for name in ("X", "Y"):
        E = samples.overlap_graph(same=name == "X", p=5, k=4)
        if dest:
            np.savetxt(dest / f"E-{name}.csv", E, delimiter=",", fmt=["%d", "%d", "%.8g"])
        r = h.analyze(E, kind="graph", graph_mode="flag", maxdim=4)
        z = h.torsion(r)
        bars = h.torsion_overlap(z, 4, 5, 2, 1)
        print(name, z["early_stop"], "H4 overlap", ", ".join(f"[{b}, {d})" for b, d in bars))
        same_summary.append((z["intervals"], z["classes"]))
        assert bars == [(3 if name == "X" else 4, 5), (4, 5)]
    assert same_summary[0] == same_summary[1]


if __name__ == "__main__":
    main()
