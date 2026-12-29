"""웹앱용: 구멍 너머의 구조(곱, cup-length, Steenrod, Massey, 국소 호몰로지, 방향성, 정수 비틀림)를 계산하고 JSON으로 보낼 수 있는
요약으로 바꿉니다. 웹앱의 계산 프로세스(worker)가 부릅니다."""
import numpy as np

TOOLS = ("cup", "cuplength", "steenrod", "massey", "local", "orientation", "torsion")


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _bars(a):
    a = np.asarray(a, float).reshape(-1, 2)
    return [[float(b), _f(d)] for b, d in a]


def _bar(p):
    return [float(p[0]), _f(p[1])]


def _opt(o, k, typ, default=None):
    v = o.get(k)
    if v is None or (isinstance(v, str) and not v.strip()):
        return default
    return typ(v)


def run(res, tool, opts=None):
    """res: hettda.Result, tool: TOOLS 중 하나, opts: 그 도구의 선택 사항 -> JSON으로 보낼 수 있는 dict."""
    o = opts or {}
    thr = _opt(o, "threshold", float)
    if thr is not None and not thr > 0:
        raise ValueError("스케일 상한은 0보다 커야 합니다.")
    mp = _opt(o, "min_persistence", float, 0.0)
    if tool == "cup":
        from .cup import cup_products
        r = cup_products(res, min_persistence=mp)
        return {"tool": tool, "bars": _bars(r["cup"]), "ref": 2, "sources": [[_bar(a), _bar(b)] for a, b in r["cup_factors"]],
                "h1": len(r["h1"]), "edges": r["edges"], "kept": r["kept"], "simplices": [None, None, r["triangles"]],
                "t": r["t"]}
    if tool == "steenrod":
        from .steenrod import steenrod_squares
        k, n = _opt(o, "k", int, 1), _opt(o, "n", int, 1)
        r = steenrod_squares(res, k=k, n=n, min_persistence=mp, threshold=thr)
        return {"tool": tool, "k": k, "n": n, "bars": _bars(r["sq"]), "ref": n + k, "sources": [[_bar(a)] for a in r["sq_source"]],
                "edges": r["edges"], "kept": r["kept"], "simplices": [int(x) for x in r["simplices"]], "t": r["t"],
                "threshold": thr}
    if tool == "massey":
        from .massey import massey_products
        r = massey_products(res, min_persistence=mp, threshold=thr, max_alive=_opt(o, "max_alive", int, 14))
        return {"tool": tool, "bars": _bars(r["massey"]), "ref": 2, "cup": _bars(r["cup"]), "h1": len(r["h1"]),
                "levels": int(r["levels"]) if np.ndim(r["levels"]) == 0 else len(r["levels"]),
                "edges": r["edges"], "kept": r["kept"], "simplices": [int(x) for x in r["simplices"]], "t": r["t"],
                "threshold": thr}
    if tool == "cuplength":
        from .cuplength import cup_length
        r = cup_length(res, maxdeg=_opt(o, "maxdeg", int), min_persistence=mp, threshold=thr)
        images = [{"k": int(k), "N": int(N), "bars": _bars(r["images"][k][N])} for k in sorted(r["images"]) for N in sorted(r["images"][k])]
        grid, cl = r["grid"], r["cl"]
        if cl is None:
            # too many bar ends for the exact grid: the same map on an even grid (a bar [b, d) covers [a, e] iff b <= a, e < d)
            top = float(res.threshold) if thr is None else thr
            grid = np.linspace(0.0, top, 121)
            cl = np.zeros((len(grid), len(grid)), dtype=np.int64)
            for k in sorted(r["images"]):
                for B in r["images"][k].values():
                    for b, d in np.asarray(B, float).reshape(-1, 2):
                        a0 = int(np.searchsorted(grid, b, "left"))
                        e1 = int(np.searchsorted(grid, d, "left")) if np.isfinite(d) else len(grid)
                        if a0 < e1:
                            blk = cl[a0:e1, a0:e1]
                            np.maximum(blk, np.triu(np.full(blk.shape, k, dtype=np.int64)), out=blk)
        return {"tool": tool, "max": int(r["max"]), "images": images,
                "grid": [float(x) for x in grid], "cl": np.asarray(cl).astype(int).tolist(),
                "edges": r["edges"], "kept": r["kept"], "simplices": [int(x) for x in r["simplices"]], "t": r["t"],
                "threshold": thr}
    if tool == "local":
        from .local import local_homology
        n = int(res.n)
        m = _opt(o, "centers", int)
        centers = None if (m is None and n <= 2000) or (m is not None and m >= n) else (m or 1000)
        lh = local_homology(res=res, r=_opt(o, "r", float), eps=_opt(o, "eps", float), window=_opt(o, "window", float, 0.5),
                            centers=centers)
        return {"tool": tool, "centers": np.asarray(lh.centers).astype(int).tolist(), "types": [str(t) for t in lh.types],
                "betti": np.asarray(lh.betti).astype(int).tolist(), "counts": {str(k): int(v) for k, v in lh.counts().items()},
                "r": float(lh.r), "eps": float(lh.eps), "window": float(lh.window), "s": float(lh.s),
                "ball": [int(np.median(lh.ball)), int(np.max(lh.ball))] if len(lh.ball) else [0, 0], "t": float(lh.t)}
    if tool == "orientation":
        from .orientation import orientability
        r = orientability(res, d=_opt(o, "d", int), gamma=_opt(o, "gamma", float, 0.0), threshold=thr)
        return {"tool": tool, "dim": int(r["dim"]), "w1": None if r["w1"] is None else [_f(r["w1"][0]), _f(r["w1"][1])],
                "orientable": r["orientable"], "valid_until": _f(r["valid_until"]), "checked_until": _f(r["checked_until"]),
                "connected_at": _f(r["connected_at"]), "cycle": None if r["cycle"] is None else [int(x) for x in r["cycle"]],
                "quality": _f(r["quality"]), "edges": int(r["edges"]), "t": float(r["t"]), "threshold": thr}
    if tool == "torsion":
        from .torsion import torsion, group_name
        r = torsion(res, maxdim=_opt(o, "maxdim", int), threshold=thr)
        lim, dims = 3000, []
        for k in range(1, r["maxdim"] + 1):
            iv = r["intervals"][k]
            # 그림용 막대: (Z/q, 몇 번째 것)마다 그만큼의 Z/q가 있는 스케일 구간
            rows = {}
            for a, b, qs in iv:
                for q in set(qs):
                    for c in range(qs.count(q)):
                        L = rows.setdefault((q, c), [])
                        if L and L[-1][1] == a:
                            L[-1][1] = b
                        else:
                            L.append([a, b])
            longest = sorted(iv, key=lambda x: -(min(x[1], res.threshold) - x[0]))[:lim]
            dims.append({"dim": k, "count": len(iv), "cut": len(iv) > lim,
                         "intervals": [[float(a), _f(b), group_name(q)] for a, b, q in sorted(longest, key=lambda x: x[0])],
                         "rows": [{"q": str(q), "copy": c + 1, "bars": _bars(sorted(L, key=lambda x: x[0] - x[1]))}
                                  for (q, c), L in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0]))[:40]],
                         "relative": None if r["relative"] is None else _bars(r["relative"][k])})
        return {"tool": tool, "dims": dims, "free": bool(r["free"]), "reached": _f(r["reached"]), "maxdim": r["maxdim"],
                "edges": r["edges"], "kept": r["kept"], "simplices": r["simplices"], "t": r["t"], "threshold": thr}
    raise ValueError("알 수 없는 도구입니다.")
