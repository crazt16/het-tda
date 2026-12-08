"""다이어그램에서 뽑는 요약과 벡터: 베티 곡선, 랜드스케이프, 퍼시스턴스 이미지, 통계."""
import numpy as np


def _clip(dgm, cap):
    """죽지 않는 막대의 death를 cap으로 바꾼 사본."""
    d = np.asarray(dgm, float).reshape(-1, 2).copy()
    d[np.isinf(d[:, 1]), 1] = cap
    return d


def betti_curve(dgm, grid):
    """각 스케일 t에서 살아 있는 막대 수 (birth <= t < death)."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    grid = np.asarray(grid, float)
    if not len(d):
        return np.zeros(len(grid), dtype=int)
    b = np.sort(d[:, 0])
    e = np.sort(d[:, 1])
    return (np.searchsorted(b, grid, side="right") - np.searchsorted(e, grid, side="right")).astype(int)


def landscape(dgm, grid, k=5, cap=None):
    """퍼시스턴스 랜드스케이프 λ_1..λ_k 를 grid 위에서 (k, len(grid))."""
    grid = np.asarray(grid, float)
    d = _clip(dgm, grid[-1] if cap is None else cap)
    out = np.zeros((k, len(grid)))
    if not len(d):
        return out
    tents = np.minimum(grid[None, :] - d[:, :1], d[:, 1:] - grid[None, :])
    tents = np.maximum(tents, 0)
    kk = min(k, len(d))
    part = -np.partition(-tents, kk - 1, axis=0)[:kk]
    out[:kk] = -np.sort(-part, axis=0)
    return out


def persistence_image(dgm, res=20, sigma=None, birth_range=None, pers_range=None, cap=None):
    """(birth, persistence) 평면의 퍼시스턴스 이미지 (res, res): 가우스 핵, 가중치 = persistence (선형).
    행 0이 persistence가 가장 작은 줄입니다. 반환: (이미지, (b0, b1), (p0, p1))"""
    d = np.asarray(dgm, float).reshape(-1, 2)
    fin = d[np.isfinite(d[:, 1])]
    if cap is not None and len(d) > len(fin):
        d = _clip(d, cap)
    else:
        d = fin
    img = np.zeros((res, res))
    if not len(d):
        return img, (0.0, 1.0), (0.0, 1.0)
    b, pz = d[:, 0], d[:, 1] - d[:, 0]
    br = birth_range or (float(b.min()), float(b.max()) if b.max() > b.min() else float(b.min()) + 1.0)
    pr = pers_range or (0.0, float(pz.max()) if pz.max() > 0 else 1.0)
    if sigma is None:
        sigma = 0.05 * max(br[1] - br[0], pr[1] - pr[0])
    gx = np.linspace(br[0], br[1], res)
    gy = np.linspace(pr[0], pr[1], res)
    wx = np.exp(-0.5 * ((gx[None, :] - b[:, None]) / sigma) ** 2)
    wy = np.exp(-0.5 * ((gy[None, :] - pz[:, None]) / sigma) ** 2)
    img = np.einsum("i,iy,ix->yx", pz, wy, wx) / (2 * np.pi * sigma * sigma)
    return img, br, pr


def summary(dgm):
    """막대 수, 죽지 않는 막대 수, persistence의 합/최대/평균, 퍼시스턴스 엔트로피 (유한 막대)."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    fin = d[np.isfinite(d[:, 1])]
    pz = fin[:, 1] - fin[:, 0]
    pz = pz[pz > 0]
    tot = float(pz.sum()) if len(pz) else 0.0
    ent = float(-(pz / tot * np.log(pz / tot)).sum()) if tot > 0 else 0.0
    return {"bars": int(len(d)), "essential": int(len(d) - len(fin)), "total_persistence": tot,
            "max_persistence": float(pz.max()) if len(pz) else 0.0, "mean_persistence": float(pz.mean()) if len(pz) else 0.0,
            "entropy": ent}


def feature_vector(dgms, grid, res=20, k=5, cap=None):
    """차수별 [통계 6, 베티 곡선, 랜드스케이프 k줄, 이미지] 를 이어 붙인 벡터와 이름."""
    vec, names = [], []
    for q, dg in enumerate(dgms):
        s = summary(dg)
        for key, val in s.items():
            vec.append(val); names.append(f"H{q}_{key}")
        bc = betti_curve(dg, grid)
        vec.extend(bc.tolist()); names.extend(f"H{q}_betti_{i}" for i in range(len(grid)))
        L = landscape(dg, grid, k, cap)
        vec.extend(L.ravel().tolist()); names.extend(f"H{q}_landscape{a + 1}_{i}" for a in range(k) for i in range(len(grid)))
        img, _, _ = persistence_image(dg, res, cap=cap)
        vec.extend(img.ravel().tolist()); names.extend(f"H{q}_image_{y}_{x}" for y in range(res) for x in range(res))
    return np.array(vec, float), names
