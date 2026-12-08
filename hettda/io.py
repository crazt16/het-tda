"""파일 읽기: 점구름 / 거리행렬 / 시계열 / 그래프 변 목록."""
import io
import os

import numpy as np


def _sniff_delim(line):
    for d in (",", "\t", ";"):
        if d in line:
            return d
    return None  # whitespace


def _is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_table(data, name="data.csv"):
    """bytes -> (header 또는 None, 문자열 행들의 목록). 주석(#)과 빈 줄은 건너뜀."""
    text = data.decode("utf-8-sig", errors="replace")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError("파일이 비어 있습니다.")
    d = _sniff_delim(lines[0])
    rows = [[c.strip().strip('"') for c in (ln.split(d) if d else ln.split())] for ln in lines]
    header = None
    if not all(_is_num(c) for c in rows[0] if c != ""):
        header = rows[0]
        rows = rows[1:]
    if not rows:
        raise ValueError("데이터 행이 없습니다.")
    return header, rows


def _numeric(header, rows):
    w = max(len(r) for r in rows)
    A = np.full((len(rows), w), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            if c != "" and _is_num(c):
                A[i, j] = float(c)
    keep = ~np.isnan(A).all(axis=0)  # 숫자가 하나도 없는 열(이름표 등)은 버림
    cols = [header[j] if header and j < len(header) else f"x{j + 1}" for j in range(w)]
    return A[:, keep], [c for c, k in zip(cols, keep) if k]


def load_array(data, name):
    """숫자 배열과 열 이름. .npy / .npz / 텍스트(CSV, TSV, 공백)."""
    ext = os.path.splitext(name)[1].lower()
    if ext == ".npy":
        A = np.load(io.BytesIO(data), allow_pickle=False)
    elif ext == ".npz":
        z = np.load(io.BytesIO(data), allow_pickle=False)
        A = z[z.files[0]]
    else:
        return _numeric(*read_table(data, name))
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise ValueError("2차원 배열이어야 합니다 (행 = 점).")
    return A, [f"x{j + 1}" for j in range(A.shape[1])]


def load_graph(data, name):
    """변 목록 (u, v[, w]) -> (꼭짓점 이름 목록, u 번호, v 번호, 가중치 또는 None).
    같은 쌍이 여러 번 나오면 가장 작은 가중치를 씁니다. 자기 자신으로 가는 변은 버립니다."""
    header, rows = read_table(data, name)
    if any(len(r) < 2 for r in rows):
        raise ValueError("변 목록의 각 행은 'u, v' 또는 'u, v, 가중치' 여야 합니다.")
    weighted = all(len(r) >= 3 and _is_num(r[2]) for r in rows)
    names, idx = [], {}
    best = {}
    for r in rows:
        a, b = r[0], r[1]
        for x in (a, b):
            if x not in idx:
                idx[x] = len(names)
                names.append(x)
        i, j = idx[a], idx[b]
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        w = float(r[2]) if weighted else 1.0
        if key not in best or w < best[key]:
            best[key] = w
    if not best:
        raise ValueError("변이 없습니다.")
    keys = sorted(best)
    u = np.array([k[0] for k in keys], dtype=np.int32)
    v = np.array([k[1] for k in keys], dtype=np.int32)
    w = np.array([best[k] for k in keys], dtype=float)
    if weighted and (not np.isfinite(w).all() or w.min() < 0):
        raise ValueError("가중치는 0 이상의 유한한 수여야 합니다.")
    return names, u, v, (w if weighted else None)


def guess_kind(A, name=""):
    """배열 모양으로 입력 종류를 추정: 정사각 대칭·대각 0 -> distance, 열 1개 -> timeseries, 그 밖 -> points."""
    n, d = A.shape
    if n == d and n >= 3 and np.allclose(A, A.T, equal_nan=True) and np.allclose(np.diag(A), 0):
        return "distance"
    if d == 1:
        return "timeseries"
    return "points"


def load_any(data, name, kind=None):
    """업로드 한 건을 raw dict로. kind: points | distance | timeseries | graph | None(자동)."""
    low = name.lower()
    if kind == "graph" or (kind is None and any(t in low for t in ("edge", "graph", "network"))):
        try:
            names, u, v, w = load_graph(data, name)
            return {"kind": "graph", "names": names, "u": u, "v": v, "w": w, "n": len(names)}
        except ValueError:
            if kind == "graph":
                raise
    A, cols = load_array(data, name)
    if A.shape[1] == 0 or not np.isfinite(A).any():
        raise ValueError("숫자로 읽을 수 있는 열이 없습니다. 쉼표·탭·공백으로 나눈 숫자 표인지 확인하세요.")
    if A.shape[0] < 2:
        raise ValueError("행이 2개 이상 필요합니다.")
    k = kind or guess_kind(A, name)
    if k == "graph":
        raise ValueError("그래프는 변 목록 텍스트 파일로 주세요.")
    if k == "distance" and A.shape[0] != A.shape[1]:
        raise ValueError(f"거리행렬은 정사각이어야 합니다 (지금 {A.shape[0]}×{A.shape[1]}).")
    return {"kind": k, "A": A, "cols": cols, "n": A.shape[0]}
