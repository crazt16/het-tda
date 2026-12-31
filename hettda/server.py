"""로컬 웹앱 서버 (표준 라이브러리만 사용).  python -m hettda serve"""
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import cycles, features, io as tio, pipeline, samples
from .distances import bottleneck, wasserstein

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_UPLOAD = 2 << 30


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.items = {}
        self.order = []
        self.next = 1
        self.tmp = tempfile.mkdtemp(prefix="hettda_")

    def add(self, name, raw, params=None):
        with self.lock:
            i = str(self.next)
            self.next += 1
            p = pipeline.default_params(raw["kind"])
            p.update(params or {})
            self.items[i] = {"id": i, "name": name, "raw": raw, "params": p, "status": "new", "error": None, "job": None,
                             "res": None, "prep": None, "sig": None, "sig_status": None, "sig_error": None, "view": None,
                             "cyc_edges": None, "rev": 0, "res_rev": 0,
                             "struct": {}, "st_status": None, "st_error": None, "st_tool": None}
            self.order.append(i)
            return self.items[i]


S = Store()


def _meta(d):
    raw = d["raw"]
    m = {"id": d["id"], "name": d["name"], "kind": raw["kind"], "n": int(raw["n"]), "status": d["status"], "error": d["error"],
         "params": d["params"], "rev": d["rev"], "sig_status": d["sig_status"], "sig_error": d["sig_error"],
         "st_status": d["st_status"], "st_error": d["st_error"], "st_tool": d["st_tool"]}
    if "A" in raw:
        m["cols"] = raw.get("cols") or [f"x{j + 1}" for j in range(raw["A"].shape[1])]
        m["shape"] = list(raw["A"].shape)
    if raw["kind"] == "graph":
        m["edges"] = int(len(raw["u"]))
        m["weighted"] = raw["w"] is not None
    j = d.get("job")
    if j:
        m["elapsed"] = time.time() - j["t0"]
        m["progress"] = _progress(j)
    return m


def _progress(j):
    try:
        with open(j["prog"]) as f:
            a, b = f.read().split()
            return [int(a), int(b)]
    except Exception:  # noqa: BLE001
        return None


def _spawn(d, job, kind):
    """작업을 따로 뜬 프로세스에서 시작하고, 끝나면 결과를 저장하는 감시 스레드를 붙입니다."""
    jd = tempfile.mkdtemp(dir=S.tmp)
    inp, outp, prog = (os.path.join(jd, x) for x in ("in.pkl", "out.pkl", "progress.txt"))
    with open(inp, "wb") as f:
        pickle.dump(job, f, protocol=4)
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "hettda.worker", inp, outp, prog], env=env, cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    j = {"proc": proc, "dir": jd, "prog": prog, "t0": time.time(), "kind": kind, "cancelled": False}
    d["job"] = j

    def watch():
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        out = None
        if os.path.exists(outp):
            try:
                with open(outp, "rb") as f:
                    out = pickle.load(f)
            except Exception as e:  # noqa: BLE001
                out = {"ok": False, "error": f"결과를 읽지 못했습니다: {e}"}
        with S.lock:
            if d.get("job") is not j:
                shutil.rmtree(jd, ignore_errors=True)
                return
            d["job"] = None
            if j["cancelled"]:
                msg = "취소했습니다."
            elif out is None:
                msg = "계산 프로세스가 중단됐습니다 (메모리 부족일 수 있습니다). 스케일 상한을 낮추거나 표본을 줄여 보세요."
                if err.strip():
                    msg += " " + err.strip().splitlines()[-1][:300]
            else:
                msg = None if out["ok"] else out["error"]
            if kind == "ph":
                if msg:
                    d["status"], d["error"] = ("new" if j["cancelled"] and d["res"] is None else "error" if not j["cancelled"] else "done"), msg
                    if j["cancelled"]:
                        d["error"] = None
                else:
                    d["res"], d["prep"] = out["res"], out["prep"]
                    d["status"], d["error"] = "done", None
                    d["sig"], d["sig_status"], d["sig_error"], d["cyc_edges"], d["view"] = None, None, None, None, None
                    d["struct"], d["st_status"], d["st_error"], d["st_tool"] = {}, None, None, None
                    d["elapsed"] = time.time() - j["t0"]
                    d["res_rev"] += 1
            elif kind == "struct":
                if msg:
                    d["st_status"], d["st_error"] = (None if j["cancelled"] else "error"), (None if j["cancelled"] else msg)
                else:
                    d["struct"][out["tool"]] = out["result"]
                    d["st_status"], d["st_error"] = "done", None
            else:
                if msg:
                    d["sig_status"], d["sig_error"] = (None if j["cancelled"] else "error"), (None if j["cancelled"] else msg)
                else:
                    d["sig"], d["sig_status"], d["sig_error"] = out["band"], "done", None
            d["rev"] += 1
        shutil.rmtree(jd, ignore_errors=True)

    threading.Thread(target=watch, daemon=True).start()


def _view(d):
    """화면용 좌표 (최대 3차원)."""
    if d["view"] is not None:
        return d["view"]
    res = d["res"]
    v = {"dims": 0, "xyz": None, "note": ""}
    P = res.points
    if P is None and res.D is not None and res.n <= 3000:
        D = np.where(np.isinf(res.D), np.nan, res.D)
        if np.isnan(D).any():
            D = np.where(np.isnan(D), np.nanmax(D) * 1.5, D)
        J = np.eye(res.n) - 1.0 / res.n
        Bm = -0.5 * J @ (D ** 2) @ J
        w, V = np.linalg.eigh(Bm)
        o = np.argsort(-w)[:3]
        P = V[:, o] * np.sqrt(np.maximum(w[o], 0))
        P = P[:, np.maximum(w[o], 0) > 1e-12 * max(w[o][0], 1e-300)]
        v["note"] = "거리행렬을 고전적 MDS로 펼친 좌표입니다 (보기용 근사)."
    elif P is None and res.edges is not None and res.n <= 3000:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import shortest_path
        u, vv, w = res.edges
        D = shortest_path(coo_matrix((w, (u, vv)), shape=(res.n, res.n)), directed=False)
        D = np.where(np.isinf(D), D[np.isfinite(D)].max() * 1.5, D)
        J = np.eye(res.n) - 1.0 / res.n
        ew, V = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
        o = np.argsort(-ew)[:3]
        P = V[:, o] * np.sqrt(np.maximum(ew[o], 0))
        v["note"] = "최단경로 거리를 고전적 MDS로 펼친 좌표입니다 (보기용 근사)."
    elif P is not None and P.shape[1] > 3:
        Q = P - P.mean(axis=0)
        _, s, Vt = np.linalg.svd(Q, full_matrices=False) if len(Q) <= 20000 else np.linalg.svd(Q[::max(1, len(Q) // 20000)], full_matrices=False)
        P = Q @ Vt[:3].T
        ev = (s[:3] ** 2).sum() / max((s ** 2).sum(), 1e-300)
        v["note"] = f"{res.points.shape[1]}차원 점을 주성분 3개로 투영했습니다 (분산의 {100 * ev:.0f}%)."
    if P is not None and P.shape[1] >= 1:
        if P.shape[1] == 1:
            P = np.c_[P, np.zeros(len(P))]
        v["dims"] = int(min(3, P.shape[1]))
        v["xyz"] = np.round(P[:, :3].astype(float), 6).tolist()
    d["view"] = v
    return v


def _dg_json(dg):
    return [[float(b), None if np.isinf(e) else float(e)] for b, e in dg]


def _payload(d):
    res = d["res"]
    out = _meta(d)
    if res is None:
        return out
    cap = res.threshold
    out.update({
        "result": {
            "n": res.n, "threshold": res.threshold, "info": res.info, "notes": res.notes, "used": res.params,
            "dgms": [_dg_json(g) for g in res.dgms],
            "summary": [features.summary(g) for g in res.dgms],
            "view": _view(d), "elapsed": d.get("elapsed"),
            "cover_radius": d["prep"].get("cover_radius") if d["prep"] else None,
            "delay": d["prep"].get("delay") if d["prep"] else None,
            "cap": cap, "res_rev": d["res_rev"],
        }})
    if d["raw"]["kind"] == "timeseries":
        A = d["raw"]["A"][:, 0]
        st = max(1, len(A) // 4000)
        out["result"]["series"] = [None if x != x else x for x in np.round(A[::st], 6).tolist()]
        out["result"]["series_step"] = st
        out["result"]["index"] = np.asarray(res.index).tolist()
    raw = d["raw"]
    if raw["kind"] == "graph" and res.n == raw["n"] and len(raw["u"]) <= 20000:
        out["result"]["graph_edges"] = np.c_[raw["u"], raw["v"]].tolist()
    if d["sig"] is not None:
        sg = d["sig"]
        out["result"]["sig"] = {"c": sg["c"], "alpha": sg["alpha"], "B": sg["B"],
                                "significant": [np.asarray(s).astype(int).tolist() for s in sg["significant"]]}
    out["result"]["structure"] = d["struct"]
    return out


def _get(i):
    d = S.items.get(str(i))
    if d is None:
        raise KeyError("없는 데이터입니다.")
    return d


def _grid(res, m=200):
    return np.linspace(0, res.threshold, m)


class H(BaseHTTPRequestHandler):
    server_version = "hettda/1.0"

    def log_message(self, *a):  # 조용히
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False, default=_default).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, e, code=400):
        self._send(code, {"error": str(e)})

    def _local(self):
        """다른 사이트의 페이지가 이 서버를 부르지 못하게: Host와 Origin이 이 서버여야 합니다."""
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "[::1]", self.server.server_address[0]):
            return False
        org = self.headers.get("Origin")
        if org and urllib.parse.urlparse(org).netloc != self.headers.get("Host"):
            return False
        return True

    def do_GET(self):
        if not self._local():
            return self._err("forbidden", 403)
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._file("index.html")
            if u.path.startswith("/static/"):
                return self._file(u.path[8:])
            if u.path == "/api/state":
                with S.lock:
                    return self._send(200, {"datasets": [_meta(S.items[i]) for i in S.order],
                                            "samples": [{"key": k, "label": v[0], "kind": v[1]} for k, v in samples.SAMPLES.items()]})
            if u.path == "/api/dataset":
                with S.lock:
                    d = _get(q["id"])
                    if q.get("rev") and int(q["rev"]) == d["rev"] and d["res"] is not None:
                        return self._send(200, _meta(d))  # 바뀐 것 없음: 가벼운 응답
                    return self._send(200, _payload(d))
            if u.path == "/api/cycle":
                return self._cycle(q)
            if u.path == "/api/vector":
                return self._vector(q)
            if u.path == "/api/export":
                return self._export(q)
            return self._err("not found", 404)
        except KeyError as e:
            return self._err(e.args[0] if e.args else "bad request", 404)
        except Exception as e:  # noqa: BLE001
            return self._err(e, 500)

    def _file(self, rel):
        path = os.path.normpath(os.path.join(STATIC, rel))
        if not path.startswith(STATIC) or not os.path.isfile(path):
            return self._err("not found", 404)
        ct = {"html": "text/html; charset=utf-8", "js": "text/javascript; charset=utf-8", "css": "text/css; charset=utf-8",
              "svg": "image/svg+xml"}.get(path.rsplit(".", 1)[-1], "application/octet-stream")
        with open(path, "rb") as f:
            self._send(200, f.read(), ct)

    def _cycle(self, q):
        with S.lock:
            d = _get(q["id"])
            res = d["res"]
            dim = int(q.get("dim", 1))
            if res is None or not 0 <= dim < len(res.dgms):
                raise ValueError(f"H{dim} 결과가 없습니다. 최고 차수를 {dim} 이상으로 두고 계산하세요.")
            bar = int(q["bar"])
            if not 0 <= bar < len(res.dgms[dim]):
                raise ValueError("그런 막대가 없습니다.")
            rr = d["res_rev"]
            cache = d["cyc_edges"] if isinstance(d["cyc_edges"], dict) else {}
            E = cache.get(dim)
        if E is None and dim >= 1:
            E = cycles.trimmed_edges(res, dim=dim)
            with S.lock:
                if d["res_rev"] == rr:
                    if not isinstance(d["cyc_edges"], dict):
                        d["cyc_edges"] = {}
                    d["cyc_edges"][dim] = E
        c = cycles.cycle(res, dim, bar, edges=E)
        self._send(200, c)

    def _vector(self, q):
        with S.lock:
            d = _get(q["id"])
            res = d["res"]
        if res is None:
            raise ValueError("먼저 계산하세요.")
        k = int(q.get("dim", 1))
        if k >= len(res.dgms):
            raise ValueError("그 차수는 계산하지 않았습니다.")
        r = max(4, min(64, int(q.get("res", 20))))
        g = _grid(res, 160)
        img, br, pr = features.persistence_image(res.dgms[k], r)
        L = features.landscape(res.dgms[k], g, int(q.get("k", 5)))
        self._send(200, {"image": np.round(img, 8).tolist(), "birth_range": br, "pers_range": pr, "grid": g.tolist(),
                         "landscape": np.round(L, 8).tolist(), "summary": features.summary(res.dgms[k])})

    def _export(self, q):
        with S.lock:
            d = _get(q["id"])
            res, sig = d["res"], d["sig"]
        if res is None:
            raise ValueError("먼저 계산하세요.")
        what = q.get("what", "diagram")
        base = "".join(c if c.isalnum() or c in "-_." else "_" for c in os.path.splitext(d["name"])[0]) or "data"
        buf = io.StringIO()
        if what == "diagram":
            buf.write("dim,birth,death,persistence" + (",significant" if sig else "") + "\n")
            for k, g in enumerate(res.dgms):
                for i, (b, e) in enumerate(g):
                    buf.write(f"{k},{float(b)!r},{'inf' if np.isinf(e) else repr(float(e))},{'inf' if np.isinf(e) else repr(float(e - b))}"
                              + (f",{int(sig['significant'][k][i])}" if sig else "") + "\n")
            return self._dl(buf.getvalue(), f"{base}_diagram.csv", "text/csv")
        if what == "features":
            r = max(4, min(64, int(q.get("res", 20))))
            vec, names = features.feature_vector(res.dgms, _grid(res, int(q.get("grid", 100))), res=r, k=int(q.get("k", 5)))
            buf.write("feature,value\n")
            for nm, x in zip(names, vec):
                buf.write(f"{nm},{float(x)!r}\n")
            return self._dl(buf.getvalue(), f"{base}_features.csv", "text/csv")
        if what == "betti":
            g = _grid(res, 400)
            buf.write("scale," + ",".join(f"betti{k}" for k in range(len(res.dgms))) + "\n")
            cs = [features.betti_curve(x, g) for x in res.dgms]
            for i, t in enumerate(g):
                buf.write(f"{float(t)!r}," + ",".join(str(int(c[i])) for c in cs) + "\n")
            return self._dl(buf.getvalue(), f"{base}_betti.csv", "text/csv")
        if what == "json":
            with S.lock:
                p = _payload(d)
            p["result"].pop("view", None)
            return self._dl(json.dumps(p, ensure_ascii=False, default=_default, indent=1), f"{base}_tda.json", "application/json")
        raise ValueError("알 수 없는 내보내기 종류입니다.")

    def _dl(self, text, fname, ct):
        self._send(200, text, ct + "; charset=utf-8", {"Content-Disposition": f'attachment; filename="{fname}"'})

    def do_POST(self):
        if not self._local():
            return self._err("forbidden", 403)
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                return self._err("파일이 너무 큽니다 (2 GB까지).", 413)
            body = self.rfile.read(n) if n else b""
            if u.path == "/api/upload":
                name = q.get("name") or "data.csv"
                raw = tio.load_any(body, name, q.get("kind") or None)
                with S.lock:
                    return self._send(200, _meta(S.add(name, raw)))
            a = json.loads(body.decode("utf-8")) if body else {}
            if u.path == "/api/sample":
                label, raw, prm = samples.make(a["name"])
                with S.lock:
                    d = S.add(label, raw, prm)
                    return self._send(200, _meta(d))
            if u.path == "/api/run":
                with S.lock:
                    d = _get(a["id"])
                    if d["job"]:
                        raise ValueError("이미 계산 중입니다.")
                    p = pipeline.default_params(d["raw"]["kind"])
                    p.update(_clean_params(a.get("params") or {}))
                    d["params"] = p
                    d["status"], d["error"] = "running", None
                    _spawn(d, {"task": "ph", "raw": d["raw"], "params": p}, "ph")
                    d["rev"] += 1
                    return self._send(200, _meta(d))
            if u.path == "/api/significance":
                with S.lock:
                    d = _get(a["id"])
                    if d["job"]:
                        raise ValueError("이미 계산 중입니다.")
                    if d["res"] is None:
                        raise ValueError("먼저 계산하세요.")
                    if d["prep"].get("edges") is not None:
                        raise ValueError("flag 모드의 그래프에는 부트스트랩을 쓸 수 없습니다. 최단경로 거리 모드에서 쓰세요.")
                    B = max(5, min(500, int(a.get("B", 30))))
                    al = min(0.5, max(0.001, float(a.get("alpha", 0.05))))
                    d["sig_status"], d["sig_error"] = "running", None
                    _spawn(d, {"task": "sig", "prep": d["prep"], "res": d["res"], "B": B, "alpha": al}, "sig")
                    d["rev"] += 1
                    return self._send(200, _meta(d))
            if u.path == "/api/structure":
                from . import structure
                with S.lock:
                    d = _get(a["id"])
                    if d["job"]:
                        raise ValueError("이미 계산 중입니다.")
                    if d["res"] is None:
                        raise ValueError("먼저 계산하세요.")
                    tool = str(a.get("tool"))
                    if tool not in structure.TOOLS:
                        raise ValueError("알 수 없는 도구입니다.")
                    opts = {k: v for k, v in (a.get("opts") or {}).items() if isinstance(v, (int, float, str)) or v is None}
                    d["st_status"], d["st_error"], d["st_tool"] = "running", None, tool
                    _spawn(d, {"task": "structure", "res": d["res"], "tool": tool, "opts": opts}, "struct")
                    d["rev"] += 1
                    return self._send(200, _meta(d))
            if u.path == "/api/cancel":
                with S.lock:
                    d = _get(a["id"])
                    j = d["job"]
                    if j:
                        j["cancelled"] = True
                        j["proc"].kill()
                return self._send(200, {"ok": True})
            if u.path == "/api/delete":
                with S.lock:
                    d = _get(a["id"])
                    if d["job"]:
                        d["job"]["cancelled"] = True
                        d["job"]["proc"].kill()
                        d["job"] = None
                    S.items.pop(d["id"])
                    S.order.remove(d["id"])
                return self._send(200, {"ok": True})
            if u.path == "/api/rename":
                with S.lock:
                    d = _get(a["id"])
                    d["name"] = str(a.get("name") or d["name"])[:120]
                    return self._send(200, _meta(d))
            if u.path == "/api/compare":
                return self._compare(a)
            return self._err("not found", 404)
        except KeyError as e:
            return self._err(e.args[0] if e.args else "bad request", 404)
        except (ValueError, json.JSONDecodeError) as e:
            return self._err(e, 400)
        except Exception as e:  # noqa: BLE001
            return self._err(e, 500)

    def _compare(self, a):
        with S.lock:
            ds = [_get(i) for i in a["ids"]]
            ds = [d for d in ds if d["res"] is not None]
            dgs = [(d["name"], d["res"].dgms) for d in ds]
        metric = a.get("metric", "bottleneck")
        qq = float(a.get("q", 2))
        md = min(len(g) for _, g in dgs) if dgs else 0
        out = {"names": [n for n, _ in dgs], "ids": [d["id"] for d in ds], "metric": metric, "dims": []}
        for k in range(md):
            n = len(dgs)
            M = [[0.0] * n for _ in range(n)]
            err = 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    x, y = dgs[i][1][k], dgs[j][1][k]
                    val, e = (bottleneck(x, y, return_error=True) if metric == "bottleneck" else wasserstein(x, y, qq, return_error=True))
                    M[i][j] = M[j][i] = None if not np.isfinite(val) else float(val)
                    err = max(err, e)
            out["dims"].append({"dim": k, "matrix": M, "trunc_error": err})
        self._send(200, out)


def _clean_params(p):
    ok = pipeline.default_params()
    out = {}
    for k, v in p.items():
        if k not in ok:
            continue
        if isinstance(v, str) and v.strip() == "":
            v = None
        out[k] = v
    for k in ("maxdim", "subsample_size", "embed_dim", "stride", "seed", "threads"):
        if out.get(k) is not None:
            out[k] = int(out[k])
    for k in ("threshold", "threshold_quantile"):
        if out.get(k) is not None:
            out[k] = float(out[k])
    if out.get("delay") is not None:
        out["delay"] = int(out["delay"])
    if "early_stop" in out:
        from .stopping import COMMON
        if out["early_stop"] not in COMMON:
            raise ValueError("조기 종료 방법을 확인하세요. 스펙트럼 판정은 구조 탭의 유리수 전용입니다.")
    if out.get("maxdim") is not None and not 0 <= out["maxdim"] <= 8:
        raise ValueError("최고 차수는 0에서 8 사이여야 합니다.")
    if out.get("threshold") is not None and not out["threshold"] > 0:
        raise ValueError("스케일 상한은 0보다 커야 합니다.")
    if out.get("threshold_quantile") is not None and not 0 < out["threshold_quantile"] <= 1:
        raise ValueError("분위수는 0과 1 사이여야 합니다.")
    return out


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    return str(o)


def serve(host="127.0.0.1", port=8765, open_browser=True):
    httpd = None
    for p in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, p), H)
            break
        except OSError:
            continue
    if httpd is None:
        raise SystemExit(f"포트 {port}~{port + 19} 를 열 수 없습니다.")
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"hettda: {url}  (끝내려면 Ctrl+C)", flush=True)
    if open_browser:
        try:
            import webbrowser
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        except Exception:  # noqa: BLE001
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with S.lock:
            for d in S.items.values():
                if d["job"]:
                    d["job"]["proc"].kill()
        shutil.rmtree(S.tmp, ignore_errors=True)
