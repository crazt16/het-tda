"""python -m hettda serve            웹앱
python -m hettda run FILE [옵션]   파일 하나를 분석해 결과 파일을 씁니다"""
import argparse
import json
import os
import sys


def _print_stop(meta):
    if not meta or meta.get("radius") is None:
        return
    print(f"  {meta['method']} 조기 종료 r={meta['radius']:.9g}, "
          f"종료 전 간선 {meta['prefix_edges']:,}/{meta['input_edges']:,}개")


def _special_run(a, prep, out, method):
    """Planning and rational runs must never first build an F2 complex."""
    from .stopping.adapter import plan_prepared, source
    summ = {"file": a.file, "kind": prep["kind"], "n": int(prep["n"]), "threshold": float(prep["threshold"]),
            "notes": prep["notes"], "coefficients": "Q" if a.rational else "F2", "maxdim": a.maxdim}
    if a.plan:
        _, _, meta = plan_prepared(prep, method, summ["coefficients"])
        summ.update(plan_only=True, early_stop=meta)
        if meta["radius"] is None:
            print("  종료 반경을 증명하지 못했습니다. 전체 분석 범위가 필요합니다.")
        name = "plan.json"
    else:
        from .rational import rational_persistence
        q = rational_persistence(source(prep), maxdim=a.maxdim, early_stop=method, threads=a.threads)
        summ.update({key: q[key] for key in ("early_stop", "edges", "kept", "simplices", "t")})
        summ["counts"] = {f"H{k}": len(rows) for k, rows in q["bars"].items()}
        with open(os.path.join(out, "rational.csv"), "w", encoding="utf-8") as f:
            f.write("dim,birth,death,persistence\n")
            for k, rows in q["bars"].items():
                print(f"  H{k}(Q) 막대 {len(rows)}개")
                for b, e in rows:
                    f.write(f"{k},{b!r},{e!r},{e-b!r}\n")
        name = "rational.json"
    _print_stop(summ["early_stop"])
    with open(os.path.join(out, name), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, allow_nan=False, indent=1)
    print("결과", out)
    return 0


def _write_overlap(out, tz, options):
    from .overlap import torsion_overlap
    prime, L, lag = options
    counts = {}
    with open(os.path.join(out, "torsion_overlap.csv"), "w", encoding="utf-8") as f:
        f.write("dim,p,long_lag,short_lag,birth,death,birth_exact,death_exact\n")
        for k in tz["steps"]:
            rows = torsion_overlap(tz, k, prime, L, lag)
            counts[f"H{k}"] = len(rows)
            for b, e in rows:
                f.write(f"{k},{prime},{L},{lag},{float(b)!r},{float(e)!r},{b},{e}\n")
    print(f"  토션 교집합 p={prime}, L={L}, ℓ={lag}, 막대 {sum(counts.values())}개")
    return {"p": prime, "long_lag": str(L), "short_lag": str(lag), "counts": counts}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hettda", description="HET 기반 TDA 분석 도구")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="로컬 웹앱을 띄웁니다")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--no-browser", action="store_true")
    r = sub.add_parser("run", help="파일 하나를 분석합니다")
    r.add_argument("file")
    r.add_argument("--kind", choices=["points", "distance", "timeseries", "graph"], help="입력 종류 (기본: 자동)")
    r.add_argument("--maxdim", type=int, default=1)
    from .stopping import COMMON, SPECTRAL
    r.add_argument("--early-stop", choices=COMMON + SPECTRAL, help="종료 반경 판정 (기본 auto, 유리수는 lew)")
    r.add_argument("--plan", action="store_true", help="단체를 만들지 않고 종료 반경만 판정합니다 (plan.json)")
    r.add_argument("--rational", action="store_true", help="유리수 계수 H1부터 계산합니다 (rational.csv, rational.json)")
    r.add_argument("--overlap", nargs=3, metavar=("P", "LONG", "SHORT"),
                   help="정수 비틀림과 두 상의 교집합을 계산합니다 (torsion_overlap.csv). 예: --overlap 5 2 1")
    r.add_argument("--threshold", type=float)
    r.add_argument("--quantile", type=float, help="쌍 거리의 분위수를 스케일 상한으로")
    r.add_argument("--normalize", choices=["none", "zscore", "minmax"], default="none")
    r.add_argument("--subsample", choices=["auto", "none", "maxmin", "random"], default="auto")
    r.add_argument("--size", type=int, default=2000, help="서브샘플 크기")
    r.add_argument("--embed-dim", type=int, default=3)
    r.add_argument("--delay", type=int)
    r.add_argument("--stride", type=int, default=1)
    r.add_argument("--graph-mode", choices=["shortest", "flag"], default="shortest")
    r.add_argument("--bootstrap", type=int, default=0, help="유의성 부트스트랩 횟수 (0: 안 함)")
    r.add_argument("--alpha", type=float, default=0.05)
    r.add_argument("--cup", action="store_true", help="H1 x H1 -> H2 cup product 바코드도 계산합니다 (cup.csv)")
    r.add_argument("--local", action="store_true", help="점마다 국소 호몰로지(다양체 차원, 특이점, 경계)를 계산합니다 (local.csv)")
    r.add_argument("--local-radius", type=float, help="국소 호몰로지 반지름 r (기본: 자동, k=8 이웃 거리의 95 백분위 x 4)")
    r.add_argument("--local-centers", type=int, help="국소 호몰로지를 계산할 점 수 (maxmin 표본; 기본: 전부)")
    r.add_argument("--local-window", type=float, default=0.5, help="창 [window*r, r] 동안 사는 막대만 셉니다 (기본 0.5)")
    r.add_argument("--steenrod", type=int, nargs=2, metavar=("K", "N"),
                   help="Steenrod square Sq^K : H^N -> H^(N+K) 의 상 바코드 (steenrod.csv). 예: --steenrod 1 1")
    r.add_argument("--torsion", type=int, nargs="?", const=0, metavar="MAXDIM",
                   help="정수 계수 H1..H_MAXDIM의 비틀림, 모든 소수와 지수 (torsion.csv, torsion_classes.csv). MAXDIM을 비우면 --maxdim과 같음")
    r.add_argument("--steenrod-threshold", type=float, help="Steenrod 계산의 스케일 상한 (기본: 전체)")
    r.add_argument("--cup-length", type=int, metavar="MAXDEG", help="k겹 cup product와 cup-length (차수 MAXDEG까지; cuplength.csv)")
    r.add_argument("--massey", action="store_true", help="삼중 Massey 곱의 바코드 (massey.csv)")
    r.add_argument("--massey-min", type=float, default=0.0, help="Massey 계산에 쓸 H1 막대의 최소 길이")
    r.add_argument("--orientation", action="store_true", help="접다발의 w1 (방향성) 판정 (점구름만)")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--out", default=None, help="결과 폴더 (기본: 파일이름_tda)")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import serve
        return serve(a.host, a.port, not a.no_browser)
    if a.cmd != "run":
        ap.print_help()
        return 1
    method = a.early_stop or ("lew" if a.rational else "auto")
    if not a.rational and method in SPECTRAL:
        ap.error("abm, lew는 --rational 계산 전용입니다.")
    if (a.rational or a.plan) and (a.overlap or a.torsion is not None or a.bootstrap or a.cup or a.local
                                  or a.steenrod or a.cup_length or a.massey or a.orientation):
        ap.error("--plan 또는 --rational은 구조 계산과 별도로 실행하세요.")
    if (a.rational or a.plan) and a.maxdim < 1:
        ap.error("조기 종료 판정과 유리수 계산은 --maxdim 1 이상이 필요합니다.")
    if a.overlap:
        from .overlap import parse_overlap
        try:
            a.overlap = parse_overlap(*a.overlap)
        except ValueError as e:
            ap.error(str(e))
        if a.torsion is None:
            a.torsion = 0
    import numpy as np
    from . import features, io as tio, pipeline, significance
    with open(a.file, "rb") as f:
        raw = tio.load_any(f.read(), os.path.basename(a.file), a.kind)
    prm = {"maxdim": a.maxdim, "threshold": a.threshold, "threshold_quantile": a.quantile, "normalize": a.normalize,
           "subsample": a.subsample, "subsample_size": a.size, "embed_dim": a.embed_dim, "delay": a.delay, "stride": a.stride,
           "graph_mode": a.graph_mode if raw["kind"] == "graph" else None, "threads": a.threads,
           "keep_edges": bool(a.cup or a.steenrod or a.cup_length or a.massey)}
    prm["early_stop"] = method
    prep = pipeline.prepare(raw, prm)
    out = a.out or os.path.splitext(a.file)[0] + "_tda"
    os.makedirs(out, exist_ok=True)
    if a.plan or a.rational:
        return _special_run(a, prep, out, method)
    res = pipeline.run_ph(prep)
    band = significance.bootstrap_band(prep, res, B=a.bootstrap, alpha=a.alpha) if a.bootstrap > 0 else None
    with open(os.path.join(out, "diagram.csv"), "w", encoding="utf-8") as f:
        f.write("dim,birth,death,persistence" + (",significant" if band else "") + "\n")
        for k, g in enumerate(res.dgms):
            for i, (b, e) in enumerate(g):
                f.write(f"{k},{float(b)!r},{float(e)!r},{float(e - b)!r}" + (f",{int(band['significant'][k][i])}" if band else "") + "\n")
    vec, names = features.feature_vector(res.dgms, np.linspace(0, res.threshold, 100))
    with open(os.path.join(out, "features.csv"), "w", encoding="utf-8") as f:
        f.write("feature,value\n")
        for nm, x in zip(names, vec):
            f.write(f"{nm},{float(x)!r}\n")
    summ = {"file": a.file, "kind": res.kind, "n": res.n, "threshold": res.threshold, "notes": res.notes, "info": res.info,
            "summary": {f"H{k}": features.summary(g) for k, g in enumerate(res.dgms)}}
    if band:
        summ["significance"] = {"alpha": a.alpha, "B": a.bootstrap, "c": band["c"],
                                "significant_bars": [int(s.sum()) for s in band["significant"]]}
    cp = None
    if a.cup:
        from .cup import cup_products
        cp = cup_products(res, threads=a.threads)
        with open(os.path.join(out, "cup.csv"), "w", encoding="utf-8") as f:
            f.write("birth,death,persistence,a_birth,a_death,b_birth,b_death\n")
            for (b, e), (fa, fb) in zip(cp["cup"], cp["cup_factors"]):
                f.write(f"{float(b)!r},{float(e)!r},{float(e - b)!r},{fa[0]!r},{fa[1]!r},{fb[0]!r},{fb[1]!r}\n")
        summ["cup"] = {"bars": int(len(cp["cup"])), "max_persistence": float(max((e - b for b, e in cp["cup"]), default=0.0)),
                       "edges": cp["edges"], "kept": cp["kept"], "triangles": cp["triangles"], "t": cp["t"]}
    st = None
    if a.torsion is not None:
        from .torsion import class_name, torsion
        tz = torsion(res, maxdim=a.torsion or None, threads=a.threads)
        with open(os.path.join(out, "torsion.csv"), "w", encoding="utf-8") as f:
            f.write("dim,start,end,torsion\n")
            for k, iv in tz["intervals"].items():
                for t0_, t1_, qs in iv:
                    f.write(f"{k},{t0_!r},{t1_!r},{'+'.join(f'Z/{q}' for q in qs)}\n")
        with open(os.path.join(out, "torsion_classes.csv"), "w", encoding="utf-8") as f:
            f.write("dim,class,order,start,end,multiple,of_order\n")     # 류 하나가 위수가 바뀔 때마다 한 줄. 다른 류의 배수가 된 뒤는 multiple, of_order
            for k, cl in tz["classes"].items():
                for i, (_, _, st_, into_) in enumerate(cl):
                    for q, t0_, t1_ in st_:
                        f.write(f"{k},{i + 1},{q},{t0_!r},{t1_!r},,\n")
                    if into_ is not None:
                        f.write(f"{k},{i + 1},,{t1_!r},{into_[0]!r},{into_[1] or ''},{into_[2] or ''}\n")
        summ["torsion"] = {"maxdim": tz["maxdim"], "free": tz["free"], "reached": None if np.isinf(tz["reached"]) else tz["reached"],
                           "intervals": {f"H{k}": len(iv) for k, iv in tz["intervals"].items()},
                           "classes": {f"H{k}": len(cl) for k, cl in tz["classes"].items()}, "t": tz["t"]}
        summ["torsion"]["early_stop"] = tz["early_stop"]
        if a.overlap:
            summ["torsion"]["overlap"] = _write_overlap(out, tz, a.overlap)
    if a.steenrod:
        from .steenrod import steenrod_squares
        k_, n_ = a.steenrod
        st = steenrod_squares(res, k=k_, n=n_, threads=a.threads, threshold=a.steenrod_threshold)
        with open(os.path.join(out, "steenrod.csv"), "w", encoding="utf-8") as f:
            f.write("birth,death,persistence,source_birth,source_death\n")
            for (b, e), (sb, sd) in zip(st["sq"], st["sq_source"]):
                f.write(f"{float(b)!r},{float(e)!r},{float(e - b)!r},{sb!r},{sd!r}\n")
        summ["steenrod"] = {"k": k_, "n": n_, "bars": int(len(st["sq"])),
                            "max_persistence": float(max((e - b for b, e in st["sq"]), default=0.0)),
                            "edges": st["edges"], "kept": st["kept"], "simplices": st["simplices"], "t": st["t"]}
    clr = msr = orr = None
    if a.cup_length:
        from .cuplength import cup_length
        clr = cup_length(res, maxdeg=a.cup_length, threads=a.threads)
        with open(os.path.join(out, "cuplength.csv"), "w", encoding="utf-8") as f:
            f.write("k,degree,birth,death,persistence\n")
            for k_, byN in sorted(clr["images"].items()):
                if k_ < 2:
                    continue
                for N_, B in sorted(byN.items()):
                    for b, e in B:
                        f.write(f"{k_},{N_},{float(b)!r},{float(e)!r},{float(e - b)!r}\n")
        summ["cup_length"] = {"maxdeg": a.cup_length, "max": clr["max"], "simplices": clr["simplices"], "t": clr["t"]}
    if a.massey:
        from .massey import massey_products
        msr = massey_products(res, min_persistence=a.massey_min, threads=a.threads)
        with open(os.path.join(out, "massey.csv"), "w", encoding="utf-8") as f:
            f.write("birth,death,persistence\n")
            for b, e in msr["massey"]:
                f.write(f"{float(b)!r},{float(e)!r},{float(e - b)!r}\n")
        summ["massey"] = {"bars": int(len(msr["massey"])), "cup_bars": int(len(msr["cup"])), "h1_used": int(len(msr["h1"])),
                          "t": msr["t"]}
    if a.orientation:
        from .orientation import orientability
        orr = orientability(res)
        summ["orientation"] = {k_: (v_ if not isinstance(v_, float) or np.isfinite(v_) else None)
                               for k_, v_ in orr.items() if k_ != "cycle"}
    lh = None
    if a.local:
        from .local import local_homology
        lh = local_homology(res, r=a.local_radius, centers=a.local_centers, window=a.local_window, threads=a.threads)
        nk = lh.betti.shape[1]
        with open(os.path.join(out, "local.csv"), "w", encoding="utf-8") as f:
            f.write("point,index,type,score,ball," + ",".join(f"betti{k}" for k in range(nk)) + "\n")
            for t, c in enumerate(lh.centers):
                oi = int(lh.index[t]) if lh.index is not None else int(c)
                f.write(f"{int(c)},{oi},{lh.types[t]},{int(lh.score[t])},{int(lh.ball[t])},"
                        + ",".join(str(int(v)) for v in lh.betti[t]) + "\n")
        summ["local"] = {"r": lh.r, "eps": lh.eps, "window": lh.window, "maxdim": nk - 1, "points": int(len(lh.centers)),
                         "types": lh.counts(), "t": lh.t}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(f"{res.kind}: 점 {res.n}개, 스케일 상한 {res.threshold:.6g}, 변 {res.info.get('edges', '?')}개, {res.info.get('t_total', 0):.2f}초")
    _print_stop(res.info.get("early_stop"))
    if a.torsion is not None and tz["early_stop"] != res.info.get("early_stop"):
        _print_stop(tz["early_stop"])
    for nt in res.notes:
        print("  참고:", nt)
    for k, g in enumerate(res.dgms):
        s_ = features.summary(g)
        line = f"  H{k}: 막대 {s_['bars']}개 (죽지 않는 것 {s_['essential']}), 가장 긴 유한 막대 {s_['max_persistence']:.4g}"
        if band:
            line += f", 유의한 막대 {int(band['significant'][k].sum())}개 (2c = {2 * band['c'][k]:.4g})"
        print(line)
    if cp is not None:
        top = ", ".join(f"[{b:.4g}, {e:.4g})" for b, e in cp["cup"][:3])
        print(f"  cup H1 x H1 -> H2: 막대 {len(cp['cup'])}개 {top} (변 {cp['edges']} -> {cp['kept']}개로 다듬어 {cp['t']:.2f}초)")
    if st is not None:
        top = ", ".join(f"[{b:.4g}, {e:.4g})" for b, e in st["sq"][:3])
        print(f"  Sq^{a.steenrod[0]} : H^{a.steenrod[1]} -> H^{sum(a.steenrod)}: 막대 {len(st['sq'])}개 {top} "
              f"(변 {st['edges']} -> {st['kept']}개, 단체 {st['simplices']}, {st['t']:.2f}초)")
    if clr is not None:
        print(f"  cup-length (차수 {a.cup_length}까지): 최대 {clr['max']} (단체 {clr['simplices']}, {clr['t']:.2f}초)")
    if msr is not None:
        top = ", ".join(f"[{b:.4g}, {e:.4g})" for b, e in msr["massey"][:3])
        print(f"  삼중 Massey 곱: 막대 {len(msr['massey'])}개 {top} (H1 막대 {len(msr['h1'])}개 사용, {msr['t']:.2f}초)")
    if orr is not None:
        if orr["w1"] is not None:
            print(f"  w1 != 0 (방향 없음): 스케일 {orr['w1'][0]:.4g}부터, 고리 꼭짓점 {len(orr['cycle'])}개")
        else:
            if orr["orientable"]:
                print(f"  w1 = 0 (방향을 줄 수 있음): w가 코사이클인 스케일 {orr['valid_until']:.4g}까지, "
                      f"확인한 스케일 {orr['checked_until']:.4g}")
            else:
                print(f"  w1: 판정 못 함 (스케일 {orr['valid_until']:.4g}에서 접틀이 이미 어긋남, 그래프 연결 "
                      f"{orr['connected_at']:.4g}; 특이점이 섞였거나 차원 추정이 틀렸을 수 있음)")
    if lh is not None:
        cnt = ", ".join(f"{k} {v}" for k, v in sorted(lh.counts().items(), key=lambda kv: -kv[1]))
        print(f"  국소 호몰로지: 점 {len(lh.centers)}개, r = {lh.r:.4g}, 창 [{lh.window * lh.eps:.4g}, {lh.eps:.4g}] -> {cnt} ({lh.t:.2f}초)")
    if a.torsion is not None:
        if tz["free"]:
            print(f"  비틀림: 모든 소수에서 없음 (H1..H{tz['maxdim']}; 바코드가 모든 체에서 같음), {tz['t']:.2f}초")
        else:
            for k, cl in tz["classes"].items():
                print(f"  H{k}(Z)의 비틀림: " + (", ".join(
                    f"{class_name(st_, into_)} [{', '.join(f'{x:.4g}' for x in [b] + [s_[2] for s_ in st_] + ([into_[0]] if into_ else []))})" for b, e, st_, into_ in cl[:5])
                    + (f" 외 {len(cl) - 5}개" if len(cl) > 5 else "") if cl else "없음"))
            if not np.isinf(tz["reached"]):
                print(f"  (수가 너무 커져 계산량 한도에서 멈춤: 스케일 {tz['reached']:.4g}까지만 계산)")
    print("결과:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
