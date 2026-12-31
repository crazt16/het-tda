"""hettda: HET(정확한 Vietoris-Rips 퍼시스턴트 호몰로지) 위에 만든 TDA 분석 도구.

    import hettda
    res = hettda.analyze(points, maxdim=2)            # 점구름
    res = hettda.analyze(D, kind="distance")          # 거리행렬
    res = hettda.analyze(series, kind="timeseries", embed_dim=3, delay=8)
    res = hettda.analyze(edges, kind="graph")         # (u, v[, w]) 변 목록
    res.dgms            # 차수별 (k, 2) 배열, 죽지 않는 막대는 death = inf
    hettda.bottleneck(res.dgms[1], other.dgms[1])
    hettda.cup_products(res)["cup"]                   # H1 x H1 -> H2 cup product 바코드
    hettda.local_homology(res).types                  # 점마다 국소 모양: '1', '2' (다양체 차원), 'singular', 'boundary'
    hettda.steenrod_squares(res, k=1, n=1)["sq"]      # Sq^k : H^n -> H^(n+k) 의 상 바코드 (토러스와 클라인 병을 가름)
    hettda.cup_length(res, maxdeg=3)["max"]            # k겹 cup product와 퍼시스턴트 cup-length (3-토러스: 3)
    hettda.massey_products(res)["massey"]             # 삼중 Massey 곱의 바코드 (cup이 0일 때의 다음 층)
    hettda.torsion(res)["intervals"][1]               # H_1(K_t; Z)의 비틀림: (t0, t1, [4, 9]) = Z/4 + Z/9 (모든 소수 한 번에)
    hettda.torsion(res)["classes"][1]                 # 비틀림 류마다: (t0, t1, [(4, t0, a), (2, a, t1)], None) = Z/4로 태어나 a부터 Z/2
    hettda.orientability(res)["w1"]                   # 접다발의 w1: 방향을 줄 수 없는 스케일 구간 (뫼비우스 띠)

웹앱:  python -m hettda serve
"""
import os
import sys

_het = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "het")
if _het not in sys.path:
    sys.path.insert(0, _het)

import hetpy as _hp  # noqa: E402

if not (os.path.exists(_hp.lib_path("libhet")) and os.path.exists(_hp.lib_path("libhetcyc"))):
    if os.name == "nt":
        raise ImportError("HET 엔진 DLL이 없습니다 (het\\libhet_v3.dll 등). Windows용 배포 zip을 받아 압축을 전부 풀었는지 확인하세요.")
    import subprocess
    print("hettda: 엔진이 아직 빌드되지 않았습니다. build.sh 를 실행합니다 (g++ 필요, 1~2분)…", file=sys.stderr, flush=True)
    if subprocess.call(["sh", os.path.join(os.path.dirname(_het), "build.sh")], stdout=sys.stderr) != 0:
        raise ImportError("HET 엔진 빌드에 실패했습니다. g++ (C++17)가 설치되어 있는지 확인하고 ./build.sh 를 실행하세요.")

from .pipeline import analyze, Result, prepare, default_params  # noqa: E402
from .distances import bottleneck, wasserstein  # noqa: E402
from .features import betti_curve, landscape, persistence_image, summary  # noqa: E402
from .significance import bootstrap_band  # noqa: E402
from .cycles import h1_cycle, cycle  # noqa: E402
from .cup import cup_products  # noqa: E402
from .local import local_homology, LocalResult  # noqa: E402
from .steenrod import steenrod_squares  # noqa: E402
from .cuplength import cup_length  # noqa: E402
from .massey import massey_products  # noqa: E402
from .orientation import orientability  # noqa: E402
from .torsion import torsion  # noqa: E402
from .overlap import torsion_overlap  # noqa: E402
from .stopping import Graph, plan_stop  # noqa: E402
from .rational import rational_persistence  # noqa: E402

__all__ = ["analyze", "Result", "prepare", "default_params", "bottleneck", "wasserstein", "betti_curve", "landscape",
           "persistence_image", "summary", "bootstrap_band", "h1_cycle", "cycle", "cup_products",
           "local_homology", "LocalResult", "steenrod_squares",
           "cup_length", "massey_products", "orientability", "torsion", "torsion_overlap", "Graph", "plan_stop", "rational_persistence"]
__version__ = "1.0"
