# HET TDA

HET는 Vietoris–Rips와 가중 플래그 필트레이션을 분석하는 로컬 웹앱, 명령줄 도구, Python 라이브러리입니다.
기본 F₂ 바코드와 함께 유리수 바코드, 정수 토션, 두 시차의 토션 교집합을 계산합니다.

## 조기 종료와 토션 교집합

- **조기 종료**는 고차원 단체를 만들기 전에 그래프에서 이후의 호몰로지 소멸을 증명합니다. F₂와 정수 계산에는 계수에 무관한 조건을, 유리수 계산에는 ABM과 Lew의 스펙트럼 조건도 쓸 수 있습니다.
- **교집합**은 서로 다른 두 시각에서 출발한 토션 원소의 상이 지금 얼마나 겹치는지를 막대로 표시합니다. 정수 계산에서 얻은 전이행렬을 재사용합니다.
- 웹앱에서 **조기 종료 H4**, **교집합 X**, **교집합 Y**를 선택해 보세요. X와 Y는 **구조 → 비틀림 · 교집합**에 소수 5, 긴 지연 2, 짧은 지연 1을 넣었을 때 구별됩니다.

[수학적 근거, 예제와 참고문헌](docs/stopping-and-overlap.md) · [재현 스크립트](examples/stop_overlap.py) · [한국어와 영어 소개](https://crazt16.github.io/het/)

**이 브랜치의 Windows 버전**은 [빌드 기록](https://github.com/crazt16/het-tda/actions/workflows/windows.yml?query=branch%3Aperf%2Fhet-persistence)에서 해당 커밋의 `HET-TDA-windows` 아티팩트로 받습니다. GitHub 로그인이 필요할 수 있습니다. [공용 DLL](https://github.com/crazt16/het-tda/tree/windows-dll)은 다른 브랜치의 빌드로도 바뀝니다. DLL만 교체하면 예전 앱에 새 메뉴가 생기지 않으므로 Python 코드와 DLL을 같은 빌드로 맞추세요. 아래 Releases의 정식 버전은 이 브랜치보다 이전일 수 있습니다.

## 시작

**Windows (설치 없이)**: [Releases](https://github.com/crazt16/het-tda/releases/latest)에서 `HET-TDA-windows.zip`을 받아
압축을 모두 풀고, `HET-TDA` 폴더의 `HET-TDA.bat`을 더블클릭합니다. 파이썬과 엔진이 들어 있어서 따로 설치할 것이 없습니다.
끝낼 때는 검은 창을 닫습니다.

**Windows (소스에서)**: 저장소를 받아 압축을 푼 폴더에서 `START_WINDOWS.bat` 을 더블클릭합니다. WSL 안에서 필요한 것을 알아서
설치하고 브라우저를 엽니다. (WSL이 없으면 먼저 WSL을 설치하고 다시 시작하라고 안내합니다. 그 뒤 한 번 더 더블클릭하면 됩니다.)

**macOS / Linux**: `./start.sh` (g++ 필요. macOS는 `xcode-select --install`).

직접 실행하려면: Python 3.9+, numpy, scipy, g++ (C++17)가 있는 Linux/macOS/WSL에서

    python3 -m hettda serve     # 처음에 엔진을 자동으로 빌드합니다 (1~2분)

서버는 이 컴퓨터(127.0.0.1)에서만 접속을 받고, 데이터는 밖으로 나가지 않습니다. 웹앱은 인터넷 연결 없이 동작합니다.

## 입력

| 종류 | 파일 | 처리 |
|---|---|---|
| 점구름 | CSV/TSV/공백 구분 텍스트, `.npy` (행 = 점) | 유클리드 거리의 Rips 필트레이션 |
| 거리행렬 | 정사각 대칭 행렬 | 그대로 |
| 시계열 | 열 하나(또는 여러 채널) | 지연 임베딩(차원 m, 지연 τ) 뒤 점구름으로. τ를 비우면 자기상관이 처음 1/e 아래로 내려가는 지점 |
| 그래프 | 변 목록 `u, v[, 가중치]` (이름표 가능) | 최단경로 거리(기본) 또는 변 가중치 그대로의 flag 복합체 |

종류는 파일 모양으로 자동 판단하고(정사각 대칭 → 거리행렬, 열 하나 → 시계열, 파일 이름에 edge/graph/network → 그래프),
올릴 때 직접 고를 수도 있습니다. `examples/`에 종류별 예제 파일이 있고, 웹앱의 "예제" 메뉴에도 정답이 알려진 데이터 12개가 있습니다
(클라인 병, 뫼비우스 띠, 평면을 뚫는 직선, SO(3)는 "구조" 탭을 보여 주는 예제입니다).

## 기능

- **다이어그램 · 바코드 · 베티 곡선**: 차수는 색과 모양으로 구분합니다(H0 원, H1 삼각형, H2 사각형).
- **대표 사이클 (모든 차수)**: 다이어그램의 점이나 막대를 누르면 그 특징의 대표를 데이터 위에 그립니다.
  H0은 그 스케일에서 합쳐지는 성분과 잇는 변, H1은 닫힌 길, H2는 삼각형들로 된 곡면, H3 이상은 그 차수의 단체들입니다.
  시계열은 원래 신호 위에도 표시합니다. 정확한 대표입니다: HET로 다듬은 복합체에서 경계 행렬을 축약해
  죽음 단체의 축약된 열(b에서 태어나 d에서 죽는 사이클)을 구합니다(`het/cyc.cpp`). H1은 birth 변을 지나는 가장 짧은
  닫힌 길이 같은 조건을 만족하면 그 길을 보여 줍니다.
- **cup product (H1 × H1 → H2)**: 두 1차 클래스의 곱이 2차 클래스를 만드는지를 퍼시스턴스로 봅니다. 결과는 곱의 상
  im(H1 × H1 → H2)의 바코드와, 막대마다 그 막대를 만드는 두 H1 막대입니다. 토러스와 S2 ∨ S1 ∨ S1 은 바코드가 같지만
  토러스에만 cup 막대가 생깁니다. HET로 다듬은 필트레이션(H0..H2 보존)에서 계산합니다: 다듬기의 포함 사상이 H0..H2
  동형이라 F2 코호몰로지 환 구조도 그대로이고, 결과는 다듬기 전과 같습니다 (`hettda/cup.py`, `hettda/cupbar/`).
  곱할 H1 막대 쌍은 H2 바코드로 미리 고릅니다: cup 상은 H2의 부분 모듈이라 그 막대 [b, d)마다 왼쪽 끝이 같고 d 이후까지 사는
  H2 막대가 있습니다(유도 매칭). 그래서 비용이 H1 막대 수의 제곱이 아니라 출력을 따라가고, 토러스 1만 2천 점(H1 막대 3365개)의
  cup 계산이 1.7초입니다. `analyze(..., keep_edges=True)`로 PH를 계산해 두면 그때 다듬은 변을 다시 써서 다듬기도 다시 하지 않습니다.
- **Steenrod square (Sq^k : H^n → H^(n+k))**: cup product 다음 층의 코호몰로지 연산입니다. Sq^k가 선형 사상이라 그 상
  im(Sq^k)의 바코드를 구합니다(Lupo, Medina-Mardones, Tauzin의 Steenrod 바코드). Sq^n은 제곱 a ↦ a ⌣ a 입니다.
  토러스와 클라인 병은 F2 베티수 (1, 2, 1), 긴 막대, cup 막대가 모두 같지만 Sq^1 : H^1 → H^2 막대는 클라인 병에만
  생깁니다. RP^2의 현수와 S^2 ∨ S^3 은 베티수가 같고 cup product가 둘 다 0이지만 Sq^1 : H^2 → H^3 은 앞의 것에서만 0이
  아닙니다. 코체인 공식은 Medina-Mardones의 cup-i 곱, 상의 바코드는 cup과 같은 방법(원소 순서대로 이분 탐색)으로 구하고,
  HET로 다듬은 필트레이션(H0..H_(n+k) 보존)에서 계산합니다(`hettda/steenrod.py`, `hettda/cupbar/steenrod.py`,
  `hettda/cupbar/flagk.py`). 클라인 병 3000점(maxmin 2699점)에서 PH 1.3초 뒤 Sq^1 0.6초입니다.
- **cup-length (k겹 cup product)**: 모든 차수의 곱 H^p ⌣ H^q → H^(p+q)와 k겹 곱이 H^N 안에서 생성하는 부분 모듈 I^k_N의
  바코드, 그리고 퍼시스턴트 cup-length 함수 cl(a, b) = im(H*(K_b) → H*(K_a)) 환의 cup-length (Contessoto 외)를 구합니다.
  cl(a, b) ≥ k 는 [a, b]를 덮는 I^k 막대가 있다는 뜻이라 바코드에서 바로 나옵니다. 3-토러스 3, 토러스 2, S^2 ∨ S^1 ∨ S^1 1,
  SO(3) = RP^3 은 x^3 ≠ 0 이라 3입니다(800점, 0.1초). 곱할 쌍은 cup과 같이 HET의 H^N 바코드로 미리 고릅니다.
- **삼중 Massey 곱**: cup product가 0인 곳의 다음 층입니다(보로메오 고리처럼 둘씩은 안 엮였는데 셋이 엮인 구조). 스케일마다
  V = ker(μ⊗1) ∩ ker(1⊗μ) ⊂ H^1⊗H^1⊗H^1 에서 Q = H^2/(cup 상)으로 가는 Massey 사상이 잘 정의되고, 그 상 M이 Q의 퍼시스턴스
  부분 모듈이라 바코드를 구합니다. 세 원의 한 점 합에 [[x, y], z]를 따라 원판을 붙인 복합체는 베티수 (1, 3, 1)에 cup
  product가 모두 0이지만 Massey 막대가 하나 있고, [x, y]를 따라 붙이면 cup 막대만 생깁니다. Massey 사상을 모든 텐서 위의
  선형 사상으로 쓰고(축약 기록으로 δx = a⌣b 를 품) Q가 0인 스케일은 건너뛰어, 이런 복합체에서 0.05초 안에 끝납니다.
- **방향성 (Stiefel–Whitney w1)**: 점마다 local PCA 접공간을 구하고 변마다 두 기저의 전이 행렬식 부호로 w를 만듭니다.
  w가 코사이클인 스케일에서 [w] ≠ 0 이면 방향을 줄 수 없습니다. 뫼비우스 띠, 클라인 병, RP^2 는 w1 ≠ 0, 원기둥, 토러스, 구면은
  0입니다. 뫼비우스 띠는 H^2 = 0 이라 Sq^1로는 안 보이지만 여기서는 보입니다. 방향이 뒤집히는 고리도 돌려 줍니다.
  그래프가 다 이어지기(`connected_at`) 전에 접틀 부호가 어긋나면(특이점이 섞였거나 차원이 틀림) "방향 있음"이라 하지 않고
  판정 못 함(`orientable = None`)으로 돌려 줍니다. 두 평면이 엇갈리는 점구름이 그렇습니다.
- **비틀림 (정수 계수)**: 체 하나로 구한 바코드는 Z와 Z/2를 가리지 못합니다. 필트레이션을 정수 위에서 한 번 훑어 스케일마다
  H_k(K_t; Z)의 비틀림 부분군을 모든 소수에서 지수까지(Z/4, Z/9 …) 구합니다(`hettda/torsion.py`, `het/ztor.cpp`).
  단체마다 '지금 살아 있는 류'의 좌표로 적은 정수 벡터를 들고 다니므로(정수 위의 annotation) 새 단체의 류가 0인지는 벡터 몇
  개를 더해 보면 됩니다. 맨 앞 계수가 ±1이면 그 좌표를 소거하고, 아니면 관계식을 핵에 두며, 핵의 스미스 표준형이 비틀림입니다.
  핵이 끝까지 비어 있으면 **모든 소수에서 비틀림이 없고 바코드가 어떤 체로 계산해도 같다는 증명**입니다(`free`).
  사영평면과 클라인 병, SO(3)의 H1에서 Z/2, 토러스와 구면에서는 없음으로 나옵니다. 다듬기는 정수에서도 맞는 인증서만
  쓰게 합니다. 구면 600점 H2까지: 다듬기 뒤 0.07초 (모든 열을 정수로 축약하면 10초).
  비틀림 류는 스케일 사이로 이어집니다(`classes`, `hettda/zlink.py`): "0.23에 Z/4로 태어나 0.40부터 Z/2, 0.48에 사라짐"처럼.
  유한 아벨군의 열은 일반으로 막대로 쪼개지지 않지만, 소수 p마다 층 p^j T / p^(j+1) T 는 F_p 벡터공간이라 층마다 바코드가 있고,
  p를 곱하는 전사 덕분에 태어난 때가 같은 막대끼리 짝이 지어져 류 하나가 (태어난 때, 위수가 p^j 아래로 떨어지는 때들)로 적힙니다.
  int64를 넘는 수는 크기 제한이 없는 정수로 바꿔 계산합니다.
- **웹앱의 "구조" 탭**: 위의 일곱 도구(cup, cup-length, Steenrod, Massey, 국소 호몰로지, 방향성, 비틀림)를 계산한 결과에 바로 걸 수
  있습니다. 결과는 PH와 같은 스케일 축 위의 막대로, cup-length는 구간 [a, b]마다의 지도로, 국소 호몰로지는 점마다 색으로,
  방향성은 방향이 뒤집히는 고리로 데이터 위에 그립니다. 따로 뜬 프로세스에서 돌아 취소할 수 있습니다.
- **코체인 엔진 (C++)**: Steenrod, cup-length, Massey가 쓰는 모든 차수의 코경계 축약을 `het/coch.cpp`(libhetcyc)로 옮겼습니다.
  파이썬 판과 쌍, 축약된 열, 기록이 모두 같고 20~26배 빠릅니다. 추가 축약도 힙으로 바꿔 SO(3) 800점의 Sq^1이 4.9초에서
  1.9초가 됐습니다.
- **국소 호몰로지 (점마다 모양)**: 점 x 근처가 몇 차원 다양체처럼 생겼는지, 분기·교차·꼭짓점 같은 특이점인지, 경계인지를
  퍼시스턴스로 봅니다. 국소 호몰로지 H_*(X, X − x)는 k차원 다양체의 안쪽 점에서 차수 k에만 F 하나, 경계 점에서 0,
  Y자 분기점에서 H1 = F², X자 교차점에서 H1 = F³, 평면을 뚫는 선의 교차점에서 (H1, H2) = (F², F)입니다.
  공 B = {d(x, ·) ≤ s}와 바깥 껍질 A = {d ≥ r}의 상대 퍼시스턴트 호몰로지 H_*(VR_t(B), VR_t(A))를 구하는데, 새 꼭짓점 하나를
  A의 점들과 값 0인 변으로 이은 flag 복합체가 VR_t(B) ∪ Cone(VR_t(A))라서 HET의 flag PH 한 번으로 정확히 나옵니다
  (`hettda/local.py`). 상대 사슬의 생성원은 안쪽 점을 가진 단체뿐이라 s = 2r이면 충분하고(절단), 공통 안쪽 이웃이 없는
  껍질 쪽 변도 빼고 계산합니다(결과는 같음). 창 [r/2, r] 동안 사는 막대 수를 차수별로 세어 점을 '1', '2'(다양체 차원),
  'singular', 'boundary'로 나눕니다. 점마다 HET를 한 번 부르고 점들을 스레드로 나눠 계산합니다: 곡면 위 1만 2천 점에서
  점 하나(공 안 약 850점)에 한 스레드로 13–23 ms, 두 스레드로 절반입니다.
- **최고 차수는 숫자로 입력**합니다 (0–8). 차수가 높을수록 단체가 급격히 늘어 오래 걸립니다.
- **유의성**: 데이터를 복원추출로 B번 다시 뽑아 원래 다이어그램과의 bottleneck 거리 분포를 구하고, (1−α) 분위수 c에 대해
  persistence > 2c 인 막대를 유의하다고 표시합니다.
- **다이어그램 간 거리**: bottleneck(정확), 2-Wasserstein. 여러 데이터의 쌍별 거리 행렬을 차수별로 보여 줍니다.
- **ML용 벡터화**: 차수별 통계 6개, 베티 곡선, 퍼시스턴스 랜드스케이프, 퍼시스턴스 이미지. CSV/JSON으로 내보냅니다.
- **큰 데이터**: 스케일 상한(값 또는 쌍 거리 분위수)을 주거나, maxmin 표본을 씁니다. 변 수가 예산을 넘을 것 같으면
  자동으로 maxmin 표본으로 줄이고, 표본의 덮개 반지름 r과 오차 상한(bottleneck ≤ 2r)을 알려 줍니다.
  계산은 따로 뜬 프로세스에서 돌아 언제든 취소할 수 있습니다.

## 명령줄

`examples/stop_overlap.py --out demo`를 Python으로 실행하면 아래 예제 파일이 생깁니다.

    python -m hettda run demo/D.csv --kind distance --maxdim 4 --plan --rational --early-stop abm
    python -m hettda run demo/D.csv --kind distance --maxdim 4 --rational --early-stop lew
    python -m hettda run demo/E-X.csv --kind graph --graph-mode flag --maxdim 4 --overlap 5 2 1

종료 반경은 `plan.json`, 유리수 결과는 `rational.csv`와 `rational.json`, 교집합은 `torsion_overlap.csv`에 씁니다.
`--early-stop none`으로 조기 종료를 끌 수 있습니다. `--overlap`은 정수 계산도 함께 실행합니다.

    python -m hettda run examples/torus.csv --maxdim 2 --bootstrap 30
    python -m hettda run examples/lorenz_x.csv --embed-dim 3 --stride 4
    python -m hettda run examples/ring_edges.csv --graph-mode shortest
    python -m hettda run big.npy --maxdim 2 --threshold 0.08 --subsample none
    python -m hettda run examples/torus.csv --maxdim 2 --cup
    python -m hettda run points.csv --local --local-centers 2000
    python -m hettda run klein.csv --maxdim 2 --steenrod 1 1     # Sq^1 : H^1 -> H^2
    python -m hettda run t3.csv --maxdim 3 --threshold 1.6 --cup-length 3
    python -m hettda run data.csv --maxdim 2 --massey --massey-min 0.2
    python -m hettda run mobius.csv --orientation
    python -m hettda run klein.csv --maxdim 2 --torsion          # 정수 비틀림, 모든 소수 한 번에

결과 폴더(`파일이름_tda/`)에 `diagram.csv`, `features.csv`, `summary.json`을 씁니다 (`--cup`이면 `cup.csv`,
`--local`이면 점마다 type, score, 차수별 막대 수를 적은 `local.csv`, `--steenrod K N`이면 `steenrod.csv`,
`--cup-length D`이면 `cuplength.csv`, `--massey`면 `massey.csv`, `--torsion`이면 `torsion.csv`(스케일마다의 군)와 `torsion_classes.csv`(이어진 류)도. `--orientation`은 summary.json에 적습니다).
옵션은 `python -m hettda run -h`.

## 파이썬

```python
from hettda import analyze, rational_persistence, torsion, torsion_overlap, samples

r = analyze(samples.overlap_graph(), kind="graph", graph_mode="flag", maxdim=4)
z = torsion(r)
print(torsion_overlap(z, 4, 5, 2, 1))  # [3,5), [4,5)
q = rational_persistence(samples.six_parts(), kind="distance", maxdim=4, early_stop="abm")
print(q["bars"][4])  # [(1.0, 1.5)]
```

    import hettda
    res = hettda.analyze(X, maxdim=2)                       # res.dgms[k]: (막대 수, 2), 죽지 않는 막대는 death = inf
    res = hettda.analyze(D, kind="distance", maxdim=1)
    res = hettda.analyze(x, kind="timeseries", embed_dim=3, delay=8)
    res = hettda.analyze(edges, kind="graph")
    hettda.bottleneck(res.dgms[1], other.dgms[1]); hettda.wasserstein(a, b, q=2)
    hettda.cycle(res, 1, 0)                                 # 가장 긴 H1 막대의 대표 사이클 (dim, 막대 번호)
    res = hettda.analyze(X, maxdim=2, keep_edges=True)      # keep_edges: cup_products가 다듬은 변을 다시 씀
    cp = hettda.cup_products(res)                           # cp['cup']: cup 바코드, cp['cup_factors']: 곱하는 H1 막대 둘
    lh = hettda.local_homology(res)                         # 또는 X=점구름, D=거리행렬; centers=정수면 maxmin 표본 수
    lh.types; lh.betti; lh.score                            # 점마다 '1'/'2'/'singular'/'boundary', 차수별 막대 수, 특이한 정도
    sq = hettda.steenrod_squares(res, k=1, n=1)             # sq['sq']: im(Sq^1 : H^1 -> H^2) 바코드, sq['sq_source']: 만드는 H^1 막대
    from hettda import samples
    E = samples.rp2_flag(1)                                 # RP^2의 현수 (flag 복합체의 변 목록)
    hettda.steenrod_squares(hettda.analyze(E, kind="graph", graph_mode="flag", maxdim=3), k=1, n=2)
    cl = hettda.cup_length(res, maxdeg=3)                   # cl['images'][k][N]: I^k_N 바코드, cl['cup_length'](a, b), cl['max']
    hettda.massey_products(res, min_persistence=0.2)["massey"]   # 삼중 Massey 곱의 바코드
    o = hettda.orientability(res)                           # o['w1'] = (t0, t_end), o['orientable'], o['cycle']
    hettda.betti_curve(dgm, grid); hettda.landscape(dgm, grid, k=5); hettda.persistence_image(dgm, res=20)

부트스트랩은 `hettda.pipeline.prepare` → `run_ph` → `hettda.bootstrap_band(prep, res, B=30)` 순서로 씁니다.

## 알아둘 한계

- **유의성은 경험적 기준입니다.** 엄밀한 검정이 아니며, 기준 길이가 잡음 막대의 최댓값 근처에 놓이기 때문에 막대가 아주 많은
  차수(특히 H0)에서는 잡음의 꼬리 몇 개가 유의로 표시될 수 있습니다. 토러스 예제(점 1500)에서 H1은 2개, H2는 1개로 맞게 나오지만
  H0은 18개가 표시됩니다. flag 모드의 그래프에는 쓸 수 없습니다.
- **대표 사이클**: (birth, death)가 같은 막대가 여럿이면 같은 사이클이 나올 수 있습니다. H2 이상은 죽음 스케일까지의 단체를
  모두 나열하므로, 단체가 2천만 개를 넘으면 구하지 않고 알려 줍니다. H3 이상은 화면에 변만 그립니다. 최단경로 모드의 그래프에서는
  사이클의 변이 "거리 b 이하인 쌍"이라 원래 그래프의 변이 아닐 수 있습니다.
- 3차원을 넘는 점구름은 주성분 3개로, 거리행렬과 그래프는 고전적 MDS로 펼쳐 그립니다. 그림만 근사이고 계산은 원래 거리로 합니다.
  좌표가 없는 데이터가 3000점을 넘으면 데이터 그림은 생략합니다.
- 막대가 3000개(Wasserstein은 1500개)를 넘는 다이어그램의 거리는 긴 막대만으로 계산하고, 그때의 오차 상한을 함께 표시합니다.
- 최단경로 모드는 꼭짓점 6000개까지입니다.
- **cup product** (`cup_products`)는 F2 계수, H1 × H1 → H2만 계산합니다(모든 차수와 k겹 곱은 `cup_length`).
  계산 코드는 파이썬(numpy, scipy)입니다. `cup_products(res, min_persistence=...)`로 긴 막대끼리만 곱할 수도 있습니다(그때는
  그 막대들이 만드는 부분 모듈의 바코드). `method="reference"`는 모든 쌍을 곱하는 원래 방법으로, 대조용입니다.
- **Steenrod square**는 F2 계수만 다룹니다. n + k ≥ 3이면 사면체 이상을 파이썬(numpy)에서 나열하므로, 다듬은 뒤에도 단체가
  너무 많으면(기본 상한: 후보 6천만 개) 멈추고 알려 줍니다. 그때는 `threshold=`(명령줄 `--steenrod-threshold`)로 스케일을
  낮추세요: 다듬기가 훨씬 많이 지워 SO(3) 800점의 Sq^1 : H^2 → H^3 이 상한 2.2까지 0.07초였습니다. 그 스케일에서 살아 있는
  막대는 inf로 나옵니다. Sq^2 이상(k ≥ 2, 제곱이 아닌 것)은 공식과 코체인 수준 성질만 무작위 복합체에서 확인했고, 0이 아닌
  예(예: ΣCP^2)로는 확인하지 않았습니다.
- **cup-length**는 maxdeg 차원까지의 단체를 나열합니다(Steenrod와 같은 상한). **Massey 곱**은 1차 클래스 셋의 삼중 곱만
  다루고, 한 스케일에 살아 있는 H1 막대가 max_alive(기본 14)를 넘으면 멈춥니다: 그때 `min_persistence`를 올리세요(그러면
  그 막대들이 만드는 부분의 Massey 상). 정확성은 원뿔로 막대를 끝낸 복합체들에서 모든 단계의 F2 행렬 계산과 대조했습니다.
- **방향성**은 local PCA에 기댑니다: 표본이 다양체를 덮을 만큼 조밀해야 하고, 내재 차원(`d=`)과 이웃 수(`k=`)를 줄 수 있습니다.
  w가 코사이클인지 확인하려고 삼각형을 늘려 가며 보는데, 단체가 많아지면 거기서 멈추고 `checked_until`로 알려 줍니다.
  특이점이 있는 데이터에서는 접틀이 의미가 없어 거짓 양성이 날 수 있습니다(γ > 0일 때 시클로옥탄의 구면 쪽이 w1 ≠ 0으로
  나왔습니다). 그런 데이터는 국소 호몰로지로 특이점을 찾아 조각을 나눈 뒤 Sq^1(접틀이 필요 없음)로 판정하세요.
- **국소 호몰로지**는 반지름 r 하나의 스케일로 봅니다. 특이점에서 r 안쪽의 점도 특이점으로, 경계에서 2r 안쪽의 점은 경계로
  나옵니다. 기본 r(k=8 이웃 거리의 95 백분위 × 4)은 곡선과 곡면에서, 점 간격 정도의 잡음까지 확인했습니다. 3차원 덩어리의
  안쪽 점은 기본 설정에서 'boundary'로 나옵니다: VR 복합체가 3차원 표본을 메우려면 점 간격의 몇 배 스케일이 필요해, 상대
  H3 막대가 창보다 늦게 태어납니다. 정육면체 안의 4만 점에서 `window=0.85`, `r=hettda.local.suggest_radius(X, factor=2)`로
  안쪽 점 20개 중 15개가 '3'으로 나왔습니다. 표본이 곡률에 비해 성기면(점 1000개 토러스처럼 공이 관을 감쌀 만큼 r을 키워야
  하는 경우) 대부분 'boundary'로 나옵니다. 시클로옥탄(24차원, 6040점)에서는 기본 r(1.08)이 너무 커서 r = 0.6을 직접 줬습니다.
- **비틀림**을 막대로 완전히 쪼개는 방법은 일반으로는 없습니다. 여기서는 정확히 정해지는 것만 적습니다: 스케일마다의 군, 층마다의
  바코드, 그리고 류마다 정말 사라지는 때. 어떤 류가 다른 류의 p배가 되면(Z/3이 새로 생긴 Z/9 안으로 들어가면) "Z/9의 3배"로 이어서
  적습니다. 같은 때 난 류가 여럿이면 어느 류의 배수인지는 가리키지 못할 수 있습니다.
- 무작위 거리 행렬처럼 비틀림이 폭발하는 입력에서는 수가 수백 자리까지 커져 느려집니다(H1, 코어 2개에서 450점 5초, 500점 10초,
  600점 45초쯤). 한도 없이 끝까지 가고, 웹앱에서는 취소할 수 있습니다. 이때 `relative`(체에 따라 바코드가 달라질 수 있는 곳)를 끝내
  가리지 못한 짧은 구간이 남을 수 있고 `unsure`로 알려 줍니다. `exact=True`면 그것까지 가립니다. 소인수분해가 안 되는 큰 위수는
  나누지 않은 채로 보여 줍니다. 다듬은 뒤의 단체가 2천만 개를 넘으면 멈추고 알려 줍니다.
- 웹앱의 데이터와 결과는 서버 메모리에만 있습니다. 서버를 끄면 사라지므로 필요한 것은 내보내 두세요.

## 점검

    python tests/test_stopping.py

같은 반경에 들어오는 간선, 엄격한 스펙트럼 경계, H₀, 상대 토션, H₆, 교집합의 중복도, 웹 요약과 CLI 파일을 검사합니다.

    python tests/test_hettda.py

### 엔진 속도 비교

H0만 구할 때는 큰 변 목록을 가중치 구간별로 처리하고 모든 점이 연결되면 멈춥니다. H1까지 구할 때는
가중치가 같은 변을 하나씩 추가하면서 그 변으로 완성되는 삼각형을 처리합니다. 같은 값에서 생겼다 사라지는 막대는
출력에서 제외되고 그 값을 모두 처리한 복합체는 같습니다. H2 이상에서는 다음 차수 계산에 필요한 쌍을 보존하도록
기존 순서를 유지합니다. 변이 많은 점구름은 한 격자 칸 안에서도 여러 스레드가 행을 나눠 처리합니다.

다음 최적화는 필트레이션의 값을 유지합니다. 논문에서 사용한 원리와 이 엔진에 맞춰 추가한 처리를 구분하면 다음과 같습니다.

- **H0**에 [Filter-Kruskal](https://doi.org/10.1137/1.9781611972894.5)의 가벼운 변 우선 처리를 적용합니다.
  짧은 변으로 연결된 성분을 구하고, 성분이 64개 이하면 각 성분 쌍을 처음 연결하는 변만 추가로 저장합니다.
  저차원 점구름은 먼저 더 작은 반경의 변만 저장할 수 있습니다. 모든 점이 연결되지 않으면 원래 상한으로 다시 계산합니다.
  `info["edges"]`는 원래 상한에서 센 변 수입니다.
- **H1**까지 계산할 때 [Koyama 외의 상대 근방 그래프 조건](https://arxiv.org/abs/2307.16333)을 이용합니다.
  살아 있는 H1 막대가 없고 한 구간의 모든 변이 각각 더 짧은 두 변과 삼각형을 만들면 그 구간의 인접 정보 갱신을 미룹니다.
  다음 구간을 판정할 수 없으면 미룬 변을 모두 넣고 다시 확인합니다.
- **H2**까지 순방향으로 계산할 때 [Bauer의 apparent pair 정리](https://arxiv.org/abs/1908.02518)와
  [Bauer 외의 생성 순서](https://arxiv.org/abs/2411.05495)를 이용합니다. 같은 값의 변이 하나뿐인 단계에서
  첫 삼각형의 짝은 다음 차수에서 재구성할 수 있어 해시 테이블에 따로 저장하지 않습니다.
- **간선 제거**는 [Glisse와 Pritam의 지배 조건](https://doi.org/10.4230/LIPIcs.SoCG.2022.44)을 이용합니다.
  나중에 공통 이웃이 될 점들도 지금 원뿔 꼭짓점에 연결돼 있는지 비트 단위로 확인합니다.
  이 조건으로 결론이 나지 않으면 기존 방식으로 각 시점의 연결을 확인합니다.

빌드한 두 라이브러리를 아래와 같이 지정하면 입력별로 첫 실행을 제외하고 번갈아 시간을 잽니다. 출력은 한 줄에
한 입력의 JSON이며 각 차수의 (출생, 소멸) 쌍을 중복과 무한대까지 비교합니다. 불일치하면 중단합니다.

    python tests/bench_ph.py --baseline old.dll --candidate new.dll --repeat 7
    python tests/bench_ph.py --baseline old.dll --candidate new.dll --repeat 7 --filters

`--filters`는 성분이 떨어진 점구름과 거리행렬, 격자 등 6개 입력을 따로 검사합니다.
환경 변수 `FPH_NOFILTER=1`로 H0의 짧은 변 우선 처리와 H1의 갱신 지연을 끌 수 있습니다.

Linux와 macOS에서는 DLL 대신 빌드한 .so 경로를 씁니다. 한 스레드로 비교하려면 `--threads 1`을 추가합니다.

### 기본 검사 항목

정답이 알려진 모양(원, 두 원, 토러스, 구면, 주기 신호, 고리 그래프), bottleneck의 전수 대조, 모든 H1 막대의 대표 사이클,
cup product, Steenrod square(토러스·클라인 병, RP^2와 그 현수들, 모든 단계에서 F2 행렬 계산과 대조),
cup-length(3-토러스, SO(3)), Massey 곱([[x,y],z] 복합체, 끝나는 막대), 방향성(뫼비우스 띠·원기둥, 클라인 병·토러스),
C++ 코경계 축약 = 파이썬 축약,
정수 비틀림(사영평면, Z/3·Z/4·Z/5·Z/9 공간, 클라인 병, 현수; 경계 행렬 전체의 스미스 표준형과 대조. 류 잇기는 H1을 마음대로 정한
복합체에서 격자의 지표로 구한 층별 랭크, 류가 사라지는 때와 대조. 체에 따라 달라지는 구간은 가능한 모든 소수의 바코드와 대조),
국소 호몰로지(분기점·교차점·구면, 원뿔 없이 상대 사슬 복합체의 랭크로 센 베티수와 대조),
파일 읽기, 웹 API(업로드·계산·취소·내보내기·비교·구조 도구)를 확인합니다.

## 구성

    het/        HET v55 엔진 (het.cpp, fph.cpp, hetpy.py, hetph.py) + cyc.cpp (대표 사이클), coch.cpp (코경계 축약),
                ztor.cpp (정수 비틀림)
    hettda/     분석 코드 (pipeline, features, distances, significance, cycles, cup, steenrod, cuplength, massey,
                orientation, local, torsion, overlap, rational, stopping), 서버, 웹앱용 요약(structure), 화면(static/)
                cupbar/  모든 차수의 flag 코호몰로지, cup product와 k겹 곱, Steenrod square, Massey 곱 (F2, 정확)
    examples/   예제 파일
    tests/      점검 스크립트
