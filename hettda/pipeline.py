"""입력 -> 거리 구조 -> HET로 퍼시스턴트 호몰로지."""
import time
from dataclasses import dataclass, field

import numpy as np

import hetph
import hetpy


def default_params(kind="points"):
    return {
        "maxdim": 1,
        "threshold": None,        # None: 자동 (enclosing radius: 유한 막대를 하나도 잃지 않는 최소 스케일)
        "threshold_quantile": None,  # 0..1: 쌍 거리의 분위수를 스케일 상한으로
        "normalize": "none",      # none | zscore | minmax  (점구름/시계열)
        "columns": None,          # 쓸 열 번호 목록 (None: 전부)
        "subsample": "auto",      # auto | none | maxmin | random
        "subsample_size": 2000,
        "seed": 0,
        "embed_dim": 3, "delay": None, "stride": 1,   # 시계열 지연 임베딩 (delay None: 자기상관으로 고름)
        "graph_mode": "shortest" if kind == "graph" else None,  # shortest: 최단경로 거리 / flag: 변 가중치 그대로
        "threads": 0,
        "early_stop": "auto",    # F2 및 정수에 공통인 소멸 조건. none으로 끌 수 있습니다.
        "edge_budget": None,      # auto 서브샘플의 변 수 상한 (None: 차수에 따라)
        "keep_edges": False,      # maxdim >= 2일 때 HET가 다듬은 변 목록을 Result.trimmed에 남김 (cup_products가 다시 다듬지 않음)
    }


@dataclass
class Result:
    dgms: list
    kind: str
    n: int
    threshold: float
    info: dict = field(default_factory=dict)
    points: np.ndarray = None    # 분석에 쓴 점 (n, d); 거리행렬/그래프는 None
    D: np.ndarray = None         # 분석에 쓴 거리행렬 (정사각); 점구름은 None
    edges: tuple = None          # (u, v, w) 그래프 flag 모드
    index: np.ndarray = None     # 분석에 쓴 점들의 원래 번호
    notes: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    trimmed: tuple = None        # keep_edges: (rows, cols, vals, p) HET가 다듬은 변 (H0..H_p 보존), 분석에 쓴 점 번호


def auto_delay(x, max_lag=None):
    """자기상관이 처음 1/e 아래로 내려가는 지연."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 8 or not np.any(x):
        return 1
    max_lag = max_lag or max(2, n // 4)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:max_lag]
    ac /= ac[0]
    below = np.nonzero(ac < 1 / np.e)[0]
    return int(below[0]) if len(below) else max(1, max_lag // 4)


def takens(A, m, tau, stride=1):
    """(T, c) 시계열 -> (T - (m-1)tau, m*c) 지연 벡터."""
    A = np.asarray(A, float)
    if A.ndim == 1:
        A = A[:, None]
    T = A.shape[0] - (m - 1) * tau
    if T < 3:
        raise ValueError(f"시계열이 너무 짧습니다: 길이 {A.shape[0]}, 임베딩 차원 {m}, 지연 {tau}.")
    P = np.concatenate([A[i * tau:i * tau + T] for i in range(m)], axis=1)
    return P[::max(1, int(stride))]


def _maxmin(n, dist_from, m, seed):
    """greedy maxmin (farthest point) 표본. dist_from(i) -> i에서 모든 점까지의 거리."""
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    idx = [first]
    dmin = np.asarray(dist_from(first), float).copy()
    for _ in range(m - 1):
        j = int(np.argmax(dmin))
        if dmin[j] <= 0:
            break
        idx.append(j)
        dmin = np.minimum(dmin, dist_from(j))
    return np.array(sorted(idx))


def _pair_sample(n, dist_pairs, seed, k=20000):
    rng = np.random.default_rng(seed + 1)
    i = rng.integers(0, n, k)
    j = rng.integers(0, n, k)
    ok = i != j
    return dist_pairs(i[ok], j[ok])


def _budget(p):
    if p.get("edge_budget"):
        return float(p["edge_budget"])
    md = int(p["maxdim"])
    return {0: 5e7, 1: 2e7, 2: 3e6}.get(md, 1e6)


def prepare(raw, params=None):
    """raw(dict: io.load_any의 결과 또는 같은 모양) -> 분석 대상 dict:
    {'kind', 'points' | 'D' | 'edges', 'n', 'index', 'threshold', 'notes', 'est_edges'}"""
    p = default_params(raw["kind"])
    p.update({k: v for k, v in (params or {}).items() if v is not None or k in ("threshold", "delay")})
    notes = []
    kind = raw["kind"]
    out = {"kind": kind, "notes": notes, "params": p}
    seed = int(p["seed"])

    if kind == "graph":
        n, u, v, w = raw["n"], raw["u"], raw["v"], raw["w"]
        mode = p.get("graph_mode") or "shortest"
        if mode == "flag":
            u, v = np.asarray(u), np.asarray(v)
            ww = np.ones(len(u)) if w is None else np.asarray(w, dtype=float)
            threshold = float(ww.max(initial=0.))
            if p.get("threshold") is not None:
                threshold = float(p["threshold"])
                if threshold < 0 or not np.isfinite(threshold):
                    raise ValueError("스케일 상한은 유한한 음이 아닌 값이어야 합니다.")
                if not np.isfinite(ww).all():
                    raise ValueError("간선 가중치는 유한해야 합니다.")
                keep = ww <= threshold
                u, v, ww = u[keep], v[keep], ww[keep]
            out.update(kind="graph", n=n, edges=(u, v, ww), index=np.arange(n), threshold=threshold,
                       est_edges=len(u), names=raw.get("names"))
            if w is None:
                notes.append("가중치가 없는 그래프의 flag 복합체: 모든 변이 값 1에 들어옵니다. 최단경로 거리 모드가 더 많은 정보를 줍니다.")
            return out
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import shortest_path
        ww = np.ones(len(u)) if w is None else w
        if n > 6000:
            raise ValueError(f"최단경로 모드는 꼭짓점 6000개까지입니다 (지금 {n}). flag 모드를 쓰세요.")
        G = coo_matrix((ww, (u, v)), shape=(n, n))
        D = shortest_path(G, method="D", directed=False, unweighted=w is None)
        if np.isinf(D).any():
            notes.append("그래프가 연결되어 있지 않습니다. 성분 사이의 거리는 무한대로 두어 서로 이어지지 않습니다.")
        raw = {"kind": "distance", "A": D, "n": n, "names": raw.get("names")}
        kind = "distance"
        out["kind"] = "graph"
        out["names"] = raw.get("names")

    if kind in ("points", "timeseries"):
        A = np.asarray(raw["A"], float)
        cols = p.get("columns")
        if cols:
            A = A[:, [c for c in cols if 0 <= c < A.shape[1]]]
        idx0 = np.arange(A.shape[0])
        if kind == "timeseries":
            good = np.isfinite(A).all(axis=1)
            if not good.all():
                notes.append(f"값이 빠진 시점 {int((~good).sum())}개를 선형 보간했습니다.")
                t = np.arange(len(A))
                for c in range(A.shape[1]):
                    g = np.isfinite(A[:, c])
                    A[:, c] = np.interp(t, t[g], A[g, c])
            if p["normalize"] == "zscore":
                s = A.std(axis=0); s[s == 0] = 1; A = (A - A.mean(axis=0)) / s
            elif p["normalize"] == "minmax":
                s = np.ptp(A, axis=0); s[s == 0] = 1; A = (A - A.min(axis=0)) / s
            m = int(p["embed_dim"])
            tau = p["delay"]
            if tau is None:
                tau = auto_delay(A[:, 0])
                notes.append(f"지연 τ = {tau} (자기상관이 처음 1/e 아래로 내려가는 지점).")
            tau = max(1, int(tau))
            out["delay"] = tau
            P = takens(A, m, tau, p["stride"])
            idx0 = np.arange(P.shape[0]) * max(1, int(p["stride"]))
        else:
            good = np.isfinite(A).all(axis=1)
            if not good.all():
                notes.append(f"값이 빠진 행 {int((~good).sum())}개를 뺐습니다.")
            P = A[good]
            idx0 = idx0[good]
            if p["normalize"] == "zscore":
                s = P.std(axis=0); s[s == 0] = 1; P = (P - P.mean(axis=0)) / s
            elif p["normalize"] == "minmax":
                s = np.ptp(P, axis=0); s[s == 0] = 1; P = (P - P.min(axis=0)) / s
        # 같은 점은 하나만 (거리 0인 쌍은 호몰로지에 아무것도 더하지 않음)
        _, first = np.unique(P, axis=0, return_index=True)
        if len(first) < len(P):
            notes.append(f"중복된 점 {len(P) - len(first)}개를 합쳤습니다.")
            first.sort()
            P, idx0 = P[first], idx0[first]
        n = P.shape[0]
        if n < 2:
            raise ValueError("점이 2개 이상 필요합니다.")
        P = np.ascontiguousarray(P)

        def dist_from(i):
            return np.sqrt(((P - P[i]) ** 2).sum(axis=1))

        def dist_pairs(i, j):
            return np.sqrt(((P[i] - P[j]) ** 2).sum(axis=1))

        def enclosing(Q):
            return float(hetpy.enclosing_radius_points(np.ascontiguousarray(Q)))

        sub = lambda ix: P[ix]  # noqa: E731
    else:
        D = np.asarray(raw["A"], float)
        n = D.shape[0]
        if D.shape[0] != D.shape[1]:
            raise ValueError("거리행렬은 정사각이어야 합니다.")
        if np.isnan(D).any():
            raise ValueError("거리행렬에 빈 값(NaN)이 있습니다.")
        if (D < 0).any():
            raise ValueError("거리는 0 이상이어야 합니다.")
        if not np.allclose(D, D.T, rtol=1e-9, atol=1e-12):
            notes.append("행렬이 대칭이 아니어서 (D + Dᵀ)/2 로 맞췄습니다.")
        D = np.minimum(D, D.T) if np.isinf(D).any() else (D + D.T) / 2
        np.fill_diagonal(D, 0)
        idx0 = np.arange(n)

        def dist_from(i):
            r = D[i].copy()
            r[np.isinf(r)] = 0  # 닿지 않는 점은 maxmin 후보에서 뒤로
            return r

        def dist_pairs(i, j):
            return D[i, j]

        def enclosing(Q):
            F = np.where(np.isinf(Q), -1, Q)
            if (F < 0).any():
                return float(F.max())
            return float(F.max(axis=1).min())

        sub = lambda ix: D[np.ix_(ix, ix)]  # noqa: E731
        P = None

    # ---- 스케일 상한과 변 수 추정, 서브샘플
    obj = P if P is not None else D
    samp = np.asarray(_pair_sample(n, dist_pairs, seed), float)
    fin = samp[np.isfinite(samp)]

    def thr_of(o):
        if p.get("threshold") is not None:
            return float(p["threshold"])
        if p.get("threshold_quantile") is not None and len(fin):
            return float(np.quantile(fin, float(p["threshold_quantile"])))
        return enclosing(o)

    thr = thr_of(obj)
    frac = float((samp <= thr).mean()) if len(samp) else 1.0
    est = frac * n * (n - 1) / 2
    mode = p["subsample"]
    index = idx0
    if mode == "auto":
        if est > _budget(p) and n > 50:
            m = int(max(50, min(n - 1, np.sqrt(2 * _budget(p) / max(frac, 1e-9)))))
            mode = "maxmin"
            notes.append(f"변이 약 {est:,.0f}개로 예상되어 maxmin 표본 {m}점으로 줄였습니다 "
                         f"(서브샘플을 '없음'으로 두면 전체를 씁니다).")
        else:
            mode = "none"
    else:
        m = int(min(n, max(2, int(p["subsample_size"]))))
    if mode in ("maxmin", "random") and m < n:
        if mode == "maxmin":
            ix = _maxmin(n, dist_from, m, seed)
        else:
            ix = np.sort(np.random.default_rng(seed).choice(n, m, replace=False))
        obj = np.ascontiguousarray(sub(ix))
        index = idx0[ix]
        n = len(ix)
        thr = thr_of(obj)
        if mode == "maxmin" and P is not None:
            # 덮개 반지름: 원래 점들이 표본에서 얼마나 떨어져 있는가 (다이어그램 오차의 상한: bottleneck <= 2r)
            from scipy.spatial import cKDTree
            r_cov = float(cKDTree(obj).query(P)[0].max())
            out["cover_radius"] = r_cov
            notes.append(f"표본의 덮개 반지름 r = {r_cov:.4g}: 전체 데이터의 다이어그램과 bottleneck 거리 2r = {2 * r_cov:.4g} 이내입니다.")
        frac = float((np.asarray(_pair_sample(n, (lambda i, j: np.sqrt(((obj[i] - obj[j]) ** 2).sum(axis=1))) if P is not None
                                              else (lambda i, j: obj[i, j]), seed)) <= thr).mean())
        est = frac * n * (n - 1) / 2
    if P is not None:
        out["points"] = obj
    else:
        out["D"] = obj
    out.update(n=n, index=index, threshold=float(thr), est_edges=float(est))
    return out


def run_ph(prep):
    """prepare의 결과 -> Result."""
    p = prep["params"]
    md = int(p["maxdim"])
    info = {"_keep_edges": True} if p.get("keep_edges") and md >= 2 else {}
    t0 = time.perf_counter()
    thr = prep["threshold"]
    from .stopping.adapter import stopped_f2
    dg = stopped_f2(prep, info)
    if dg is None:
        if prep.get("edges") is not None:
            u, v, w = prep["edges"]
            dg = hetph.flag_persistence(prep["n"], u, v, w, maxdim=md, info=info, threads=int(p["threads"]))
        elif prep.get("points") is not None:
            dg = hetph.vr_persistence(X=prep["points"], maxdim=md, threshold=thr, info=info, threads=int(p["threads"]))
        else:
            D = prep["D"]
            if np.isinf(D).any():
                D = np.where(np.isinf(D), 2 * thr + 1, D)  # 스케일 상한 밖: 들어오지 않음
            dg = hetph.vr_persistence(D=D, maxdim=md, threshold=thr, info=info, threads=int(p["threads"]))
    info["t_total"] = time.perf_counter() - t0
    kept = info.pop("_kept_edges", None)
    info.pop("_keep_edges", None)
    info = {k: (float(x) if isinstance(x, (np.floating, float)) else int(x) if isinstance(x, (np.integer,)) else x)
            for k, x in info.items() if k != "trim_stats"}
    dg = [np.asarray(d, float).reshape(-1, 2) for d in dg]
    dg = [d[np.lexsort((d[:, 0], -(np.where(np.isinf(d[:, 1]), np.inf, d[:, 1] - d[:, 0]))))] for d in dg]  # 긴 막대 먼저
    return Result(dgms=dg, kind=prep["kind"], n=prep["n"], threshold=float(thr), info=info, points=prep.get("points"),
                  D=prep.get("D"), edges=prep.get("edges"), index=prep.get("index"), notes=list(prep["notes"]), params=dict(p),
                  trimmed=kept)


def prepare_data(data, kind=None, **params):
    """Convert the public input formats without constructing any simplices."""
    if isinstance(data, dict):
        raw = data
    elif kind == "graph":
        E = np.asarray(data, float)
        u, v = E[:, 0].astype(np.int32), E[:, 1].astype(np.int32)
        raw = {"kind": "graph", "u": u, "v": v, "w": E[:, 2] if E.shape[1] > 2 else None, "n": int(max(u.max(), v.max())) + 1}
    else:
        A = np.asarray(data, float)
        if A.ndim == 1:
            A = A[:, None]
        from .io import guess_kind
        raw = {"kind": kind or guess_kind(A), "A": A, "n": A.shape[0]}
    return prepare(raw, params)


def analyze(data, kind=None, **params):
    """배열 또는 raw dict에서 F2 바코드를 계산합니다. early_stop은 기본 auto입니다."""
    return run_ph(prepare_data(data, kind, **params))
