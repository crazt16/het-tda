# HET TDA

HET(정확한 Vietoris–Rips 퍼시스턴트 호몰로지, F2 계수) 엔진 위에 만든 TDA 분석 도구입니다.
브라우저에서 쓰는 로컬 웹앱, 명령줄, 파이썬 API 세 가지로 쓸 수 있습니다. 엔진은 HET v55 그대로입니다.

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
올릴 때 직접 고를 수도 있습니다. `examples/`에 종류별 예제 파일이 있고, 웹앱의 "예제" 메뉴에도 정답이 알려진 데이터 8개가 있습니다.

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

    python -m hettda run examples/torus.csv --maxdim 2 --bootstrap 30
    python -m hettda run examples/lorenz_x.csv --embed-dim 3 --stride 4
    python -m hettda run examples/ring_edges.csv --graph-mode shortest
    python -m hettda run big.npy --maxdim 2 --threshold 0.08 --subsample none
    python -m hettda run examples/torus.csv --maxdim 2 --cup
    python -m hettda run points.csv --local --local-centers 2000
    python -m hettda run klein.csv --maxdim 2 --steenrod 1 1     # Sq^1 : H^1 -> H^2

결과 폴더(`파일이름_tda/`)에 `diagram.csv`, `features.csv`, `summary.json`을 씁니다 (`--cup`이면 `cup.csv`,
`--local`이면 점마다 type, score, 차수별 막대 수를 적은 `local.csv`, `--steenrod K N`이면 `steenrod.csv`도).
옵션은 `python -m hettda run -h`.

## 파이썬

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
- **cup product**는 지금 F2 계수, H1 × H1 → H2 (cup-length 2)만 계산하고, 웹앱에는 아직 나오지 않습니다(파이썬·명령줄).
  계산 코드는 파이썬(numpy, scipy)입니다. `cup_products(res, min_persistence=...)`로 긴 막대끼리만 곱할 수도 있습니다(그때는
  그 막대들이 만드는 부분 모듈의 바코드). `method="reference"`는 모든 쌍을 곱하는 원래 방법으로, 대조용입니다.
- **Steenrod square**는 F2 계수만 다룹니다. n + k ≥ 3이면 사면체 이상을 파이썬(numpy)에서 나열하므로, 다듬은 뒤에도 단체가
  너무 많으면(기본 상한: 후보 6천만 개) 멈추고 알려 줍니다. 그때는 `threshold=`(명령줄 `--steenrod-threshold`)로 스케일을
  낮추세요: 다듬기가 훨씬 많이 지워 SO(3) 800점의 Sq^1 : H^2 → H^3 이 상한 2.2까지 0.07초였습니다. 그 스케일에서 살아 있는
  막대는 inf로 나옵니다. Sq^2 이상(k ≥ 2, 제곱이 아닌 것)은 공식과 코체인 수준 성질만 무작위 복합체에서 확인했고, 0이 아닌
  예(예: ΣCP^2)로는 확인하지 않았습니다. 웹앱에는 아직 나오지 않습니다(파이썬·명령줄).
- **국소 호몰로지**는 반지름 r 하나의 스케일로 봅니다. 특이점에서 r 안쪽의 점도 특이점으로, 경계에서 2r 안쪽의 점은 경계로
  나옵니다. 기본 r(k=8 이웃 거리의 95 백분위 × 4)은 곡선과 곡면에서, 점 간격 정도의 잡음까지 확인했습니다. 3차원 덩어리의
  안쪽 점은 기본 설정에서 'boundary'로 나옵니다: VR 복합체가 3차원 표본을 메우려면 점 간격의 몇 배 스케일이 필요해, 상대
  H3 막대가 창보다 늦게 태어납니다. 정육면체 안의 4만 점에서 `window=0.85`, `r=hettda.local.suggest_radius(X, factor=2)`로
  안쪽 점 20개 중 15개가 '3'으로 나왔습니다. 웹앱에는 아직 나오지 않습니다(파이썬·명령줄).
- 웹앱의 데이터와 결과는 서버 메모리에만 있습니다. 서버를 끄면 사라지므로 필요한 것은 내보내 두세요.

## 점검

    python tests/test_hettda.py

정답이 알려진 모양(원, 두 원, 토러스, 구면, 주기 신호, 고리 그래프), bottleneck의 전수 대조, 모든 H1 막대의 대표 사이클,
cup product, Steenrod square(토러스·클라인 병, RP^2와 그 현수들, 모든 단계에서 F2 행렬 계산과 대조),
국소 호몰로지(분기점·교차점·구면, 원뿔 없이 상대 사슬 복합체의 랭크로 센 베티수와 대조),
파일 읽기, 웹 API(업로드·계산·취소·내보내기·비교)를 확인합니다.

## 구성

    het/        HET v55 엔진 (het.cpp, fph.cpp, hetpy.py, hetph.py) + cyc.cpp (대표 사이클)
    hettda/     분석 코드 (pipeline, features, distances, significance, cycles, cup, steenrod, local), 서버, 화면(static/)
                cupbar/  cup product (H1 × H1 → H2), 모든 차수의 flag 코호몰로지와 Steenrod square (F2, 정확)
    examples/   예제 파일
    tests/      점검 스크립트
