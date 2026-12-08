"""부트스트랩 신뢰 띠: 어느 막대가 표본 잡음보다 긴가.

데이터를 복원추출로 B번 다시 뽑아 같은 설정으로 다이어그램을 계산하고, 원래 다이어그램과의 bottleneck 거리
d_1..d_B 의 (1-α) 분위수 c 를 구합니다. persistence가 2c 보다 긴 막대(대각선에서 c 보다 먼 점)를
'유의'로 표시합니다 (Fasy 외 2014의 bottleneck 부트스트랩 방식).  Rips 필트레이션에서는 엄밀한 보장이 아니라
경험적 기준입니다: 복원추출은 점의 약 37%를 빼므로 대체로 보수적(띠가 넓음)입니다.
"""
import numpy as np

from .distances import bottleneck
from .pipeline import run_ph


def bootstrap_band(prep, res, B=30, alpha=0.05, seed=0, progress=None):
    """prep: pipeline.prepare의 결과, res: 그 Result.
    반환: {'c': [차수별 c], 'distances': (B, 차수) 배열, 'significant': [차수별 bool 배열], 'alpha', 'B'}"""
    if prep.get("edges") is not None:
        raise ValueError("flag 모드의 그래프는 다시 뽑을 '표본'이 없어 부트스트랩을 쓸 수 없습니다. 최단경로 거리 모드에서는 됩니다.")
    rng = np.random.default_rng(seed)
    n = prep["n"]
    nd = len(res.dgms)
    dist = np.zeros((B, nd))
    for t in range(B):
        ix = np.unique(rng.integers(0, n, n))
        q = dict(prep)
        q["notes"] = []
        if prep.get("points") is not None:
            q["points"] = np.ascontiguousarray(prep["points"][ix])
        else:
            q["D"] = np.ascontiguousarray(prep["D"][np.ix_(ix, ix)])
        q["n"] = len(ix)
        r = run_ph(q)
        for k in range(nd):
            # 죽지 않는 막대의 수가 달라지면(성분 수 변화 등) 유한 부분만 비교
            a, b = res.dgms[k], r.dgms[k]
            dd = bottleneck(a, b)
            if not np.isfinite(dd):
                dd = bottleneck(a[np.isfinite(a[:, 1])], b[np.isfinite(b[:, 1])])
            dist[t, k] = dd
        if progress:
            progress(t + 1, B)
    c = np.quantile(dist, 1 - alpha, axis=0)
    sig = []
    for k in range(nd):
        d = res.dgms[k]
        sig.append(((d[:, 1] - d[:, 0]) > 2 * c[k]))
    return {"c": c.tolist(), "distances": dist, "significant": sig, "alpha": alpha, "B": B}
