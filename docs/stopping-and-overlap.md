# HET의 조기 종료와 토션 교집합 바코드

HET가 간선을 다듬기 전에 그래프만으로 남은 계산을 생략할 수 있는지 판정한다. 정수 계산에서는 각 시각의 토션 부분군과 시각 사이의 전이행렬을 함께 돌려준다. 교집합 바코드는 이 행렬을 재사용한다.

## 직접 실행하기

이 문서와 같은 커밋의 Python 코드와 네이티브 라이브러리를 함께 사용한다. Windows에서 기존 설치를 보존하려면 복사본에서 실행한다. GitHub Actions의 해당 실행이 만든 Windows 번들에는 `python`과 `app`이 모두 들어 있다. 번들 폴더에서는 아래의 `python`을 `.\python\python.exe -X utf8`로 바꾼다. 소스에서 빌드하는 경우는 [README](../README.md)를 따른다.

- **웹앱**에서 예제 **조기 종료 H4**를 선택하고 계산한다. 구조 탭에서 **유리수 호몰로지**와 ABM 또는 Lew를 선택해 비교한다.
- **교집합 X**와 **교집합 Y**를 차례로 계산한다. 구조 탭의 **비틀림 · 교집합**에서 소수 `5`, 긴 지연 `2`, 짧은 지연 `1`을 입력한다. 소수를 비우면 기존 정수 결과만 계산한다.
- **명령줄**에서는 가중 그래프를 `--kind graph --graph-mode flag`로 읽는다. 기본 그래프 모드인 최단 경로 거리와 서로 다른 필트레이션이다.

```sh
python -m hettda run D.csv --kind distance --maxdim 4 --subsample none --plan --rational --early-stop abm
python -m hettda run D.csv --kind distance --maxdim 4 --subsample none --rational --early-stop lew
python -m hettda run E-X.csv --kind graph --graph-mode flag --maxdim 4 --overlap 5 2 1
```

`--plan`은 단체를 만들지 않고 `plan.json`을 쓴다. `--rational` 단독 계산은 F₂ 엔진을 먼저 실행하지 않으며 `rational.csv`와 `rational.json`을 쓴다. `--overlap`은 `--torsion`을 켜고 기존 파일에 더해 `torsion_overlap.csv`를 쓴다. 정수 차수는 `--torsion 4`처럼 따로 지정할 수 있다. 유리수와 정수 계산은 각각 실행한다.

```python
import hettda as het
from hettda import samples

D = samples.six_parts()
g = het.Graph.from_distances(D)
c = het.plan_stop(g, 4, coefficients="Q", method="abm")
print(c.method, c.radius, c.detail["evidence"])
q = het.rational_persistence(D, kind="distance", maxdim=4, early_stop="abm", subsample="none")
print(q["bars"][4], q["early_stop"], q["simplices"])

for same in (True, False):
    E = samples.overlap_graph(same=same, p=5, k=4)
    r = het.analyze(E, kind="graph", graph_mode="flag", maxdim=4)
    z = het.torsion(r)
    print(z["early_stop"], z["intervals"][4])
    print(het.torsion_overlap(z, 4, 5, 2, 1))
```

[실행 예제](../examples/stop_overlap.py)로 같은 데이터를 CSV로 저장할 수 있다. Python에서는 `plan_stop((n, [(u, v, w), ...]), k)`로 고립점까지 지정한다. 꼭짓점 번호는 0부터 시작하며 모든 꼭짓점의 탄생 시각은 0이다. 간선은 방향 없이 한 번만, 가중치는 유한한 음이 아닌 수로 준다.

## 언제 단체 생성을 멈추나

`G_r`에 가중치가 $r$ 이하인 간선을 모두 넣고 그 클리크 복합체를 $K_r$라 하자. 입력과 차수 $k$를 고정한다. $r_*$부터 모든 뒤 시각에서 $\widetilde H_j=0$이 $0\le j\le k$에 대해 성립함을 보이면, 가중치가 **엄격하게** $r_*$보다 작은 간선만 남겨 계산할 수 있다. 같은 시각에 들어오는 간선은 나누지 않는다. 살아남은 양의 차수 막대의 끝은 $r_*$이고, 비어 있지 않은 입력의 보통 $H_0$는 연결 성분 하나가 계속 남는다. 길이가 0인 막대는 생략한다. 별도의 증명이 없으면 요청한 범위 끝까지 계산한다.

| 계수와 진입점 | 종료 조건 선택 | 결과 |
| --- | --- | --- |
| F₂ · `analyze` | 기본 `auto`, 공통 조건 | `r.dgms`와 `r.info.get("early_stop")` |
| ℤ · `torsion` | 기본적으로 `r`의 설정을 계승하고 차수와 상한을 다시 확인 | `intervals`, `classes`, `relative`, `steps`, `early_stop` |
| ℚ · `rational_persistence` | 기본 `lew`, `abm` 또는 공통 조건도 지원 | 양의 차수 `bars`, `early_stop`, 꼭짓점을 제외한 `simplices` |
| 판정 전용 · `plan_stop` | `coefficients="Z"`, `"F2"`, `"Q"`, `"R"` | `Cut` 객체, 증명하지 못한 경우 `radius=inf` |

`none`은 종료 판정을 끈다. `auto`는 빠른 공통 조건을 찾는다. F₂의 자동 모드에서는 2,048점 초과, 저차원 점 구름, 긴 동시 진입 구간이 드물어 보이는 저차원 거리 자료 등에 기존 엔진을 쓴다. 표본은 탐색 비용을 줄이는 선택에만 쓰며 소멸 판정에는 모든 해당 간선을 쓴다. `keep_edges=True`로 전체 범위의 다듬은 간선이 필요한 F₂ 계산에서는 조기 종료를 건너뛴다. 표본 추출이나 입력 상한을 지정하면 모든 결과는 그 범위 기준이다. 전체 데이터를 사용하려면 `subsample="none"`을 지정한다.

### 유리수에서 스펙트럼 이용

비정규화 그래프 라플라시안 $D-A$의 두 번째로 작은 고윳값을 $\lambda_2$라 한다. ABM [7]의 충분조건은

$$
\lambda_2(G_r)>\frac{kn}{k+1}.
$$

간선이 추가될 때 라플라시안에 양의 준정부호 행렬이 더해지므로 이 부등식은 뒤에서도 유지된다. 여그래프의 라플라시안 고윳값을 $\nu_1\ge\cdots\ge\nu_n$으로 정렬하면 ABM은 $(k+1)\nu_1<n$과 같다. Lew [8]를 적용하면 $\sum_{i=1}^{k+1}\nu_i<n$으로도 충분하다. 남는 항은 0이다. 유한 정수 경계행렬의 랭크가 ℚ와 ℝ에서 같으므로 이 조건을 유리수 바코드에 쓴다. **F₂와 정수 토션에는 사용하지 않는다.**

부동소수점 계산은 후보를 찾는다. [스펙트럼 판정](../hettda/stopping/spectral.py)은 차수 부등식, 정확한 소행렬식 또는 정수로 확인한 잔차 상계 등으로 엄격한 부등식을 증명해야 종료한다. 경계값과 같거나 오차를 가릴 수 없으면 그 시각을 채택하지 않는다. `earliest`는 채택한 충분조건에 관한 표시다. 스펙트럼 탐색의 기본 한도는 1,200점이다. `best`는 공통 조건들과 정점 접기를 비교하며 ℚ·ℝ에서는 한도 안에서 Lew도 비교한다. 확정한 구간 이전의 유리수 막대는 정수 연산으로 축약하고 필요하면 다중 정밀도로 다시 계산한다.

### 모든 계수에서 쓸 수 있는 판정

- `cone`은 모든 꼭짓점과 연결된 꼭짓점을 찾는다.
- `universal`은 원뿔, 별 덮개와 여그래프 차수 조건을 탐색한다. 클리크 $A$에서 각 꼭짓점이 자신의 닫힌 이웃 바깥에 두는 원소가 최대 $b$개이고 $|A|>(k+1)b$이면 모든 $k$차 이하 단체가 $A$의 어떤 꼭짓점의 닫힌 별에 들어간다. 이 별들의 합집합은 수축 가능하다 [9]. 간선을 더해도 성립한다. 지정한 $A$는 `plan_stop(g, k, method="stars", anchors=A)`로 검사한다.
- 여그래프에서 큰 차수 $2(k+1)$개의 합이 $n$보다 작으면 그 수의 꼭짓점으로 열린 이웃 전체를 덮을 수 없다 [10]. 고립점이 있으면 원래 그래프의 원뿔이다. 모든 체에서의 소멸과 유한 생성성으로 정수 호몰로지도 소멸한다.
- `dismantle`과 `radial`은 한 점까지 정점을 접는다 [11]. 남은 모든 $x$에 대해 $d(u,x)\le \max(r_*,d(v,x))$를 보인 뒤 $v$를 $u$로 접으므로 같은 순서가 이후 모든 시각에서 유효하다. 빠른 `radial`은 중심에서 먼 순서를 시도한다. 한 시점의 수축 가능성만으로는 나중의 구멍 생성을 배제할 수 없다.

[검증 코드](../hettda/stopping/graph.py)는 찾은 공통 조건을 원래 그래프에서 별도로 확인한다. 정수 호몰로지는 종료 시점에 필요하면 영군으로 가는 화살표를 덧붙인다. $s<r_*\le t$이면 $H_j(K_t,K_s;\mathbb Z)\cong\widetilde H_{j-1}(K_s;\mathbb Z)$이므로 한 차수 아래의 과거 토션이 상대군에 남을 수 있다.

## 두 시차의 토션 교집합

소수 $p$와 지연 $L\ge\ell\ge 0$을 고정한다. $T_t$는 $H_k(K_t;\mathbb Z)$의 $p$-일차 토션이고 $T_t[p]=\ker(p:T_t\to T_t)$이다. 음의 시각에는 영군으로 둔다. 각 시각의 같은 군 $T_t$에서 다음 두 상을 교차한다.

$$
I_t=\operatorname{im}(T_{t-L}\to T_t)\cap\operatorname{im}(T_{t-\ell}[p]\to T_t).
$$

필트레이션 사상은 두 상을 각각 뒤의 상으로 보내고, 교집합의 모든 원소는 $p$배하면 0이 된다. 따라서 $I$는 유한 차원 $\mathbb F_p$ 지속 모듈이며 구간으로 분해된다 [12, 13]. 일반 정수 지속 모듈의 완전한 구간 분해를 주장하지 않는다 [14]. 고정된 시험을 여러 데이터에 적용한다는 발상은 [15]를 살펴보며 얻었다. 위 식과 구현의 근거는 유한 아벨군의 전이 사상과 체 위의 선형대수다.

[계산](../hettda/overlap.py)은 원래 변화 시각과 두 지연을 더한 시각을 순서대로 합친다. 두 구간의 전이 사상을 누적하고 격자 소거로 교집합의 생성원을 구한다. 기존 기저를 탄생 순서로 보내고 독립인 새 벡터만 추가한다. 따라서 같은 시작과 끝을 가진 막대도 중복도만큼 남는다. `z["steps"][k]`의 각 항은 `(시각, 순환군 위수 목록, 직전 군에서 오는 행렬)`이다. 시차는 스케일 단위다. Python의 유한 끝점은 입력의 10진 표기를 기준으로 한 `Fraction`이다. CSV의 `birth_exact`, `death_exact`에 정확한 값을 함께 쓴다. `inf`는 주어진 범위에서 소멸을 관측하지 못했음을 뜻한다. 계산량 제한으로 `reached`가 유한하면 그 시각에서 관측이 끝난다. 이때 경계의 막대를 실제 소멸로 해석하지 않는다.

### 재현 가능한 두 사례

| 입력 | 검산할 결과 |
| --- | --- |
| 1,000점, 크기 190인 부분 다섯 개와 50인 부분 한 개 | 반경 1.5에서 $\lambda_2=810>800$. 가중치가 1.5 미만인 간선 40개로 $H_4(\mathbb Q)$의 $[1,1.5)$ 한 개를 얻는다. 유리수 엔진에서 처리한 양의 차수 단체는 232개다. |
| 교집합 X와 Y, $k=4,p=5,L=2,\ell=1$ | X는 $[3,5),[4,5)$, Y는 $[4,5)$가 두 개다. 각 시각의 토션 군과 기존 위수 요약은 일치한다. |

두 번째 사례는 원 세 개에 원판을 붙인 뒤 세 번 현수한다. 시각 1에는 $25x=0$, 2에는 $25y=0$과 $5z=0$, 3에는 $5x=5y=0$을 부과한다. 3에서 X는 $z=x$, Y는 $z=y$로 둔다. 이때 오래된 $x$와 짧은 지연을 거쳐 온 $z$가 X에서만 만나므로 첫 막대의 시작이 달라진다. 시각 5에는 여섯 꼭짓점의 별 덮개가 성립한다. 모두 합성 예제다. 간선 가중치가 연속적이거나 증명이 늦게 성립하면 조기 종료가 더 느릴 수도 있다.

## 근거와 참고 자료

번호는 [HET 소개 페이지](https://crazt16.github.io/het/#references)의 참고문헌과 같다.

7. R. Aharoni, E. Berger, R. Meshulam. [Eigenvalues and homology of flag complexes and vector representations of graphs](https://arxiv.org/abs/math/0312482), Theorems 1.1–1.2.
8. A. Lew. [Laplacian eigenvalues of independence complexes via additive compound matrices](https://arxiv.org/abs/2307.14496), Theorem 1.4, Corollary 1.5.
9. J. A. Barmak. [Star clusters in independence complexes of graphs](https://arxiv.org/abs/1007.0418), Lemma 3.2.
10. H. Dao, J. Schweig. [Projective Dimension, Graph Domination Parameters, and Independence Complex Homology](https://arxiv.org/abs/1110.2841), Corollaries 6.6–6.7.
11. J.-D. Boissonnat, S. Pritam. [Computing Persistent Homology of Flag Complexes via Strong Collapses](https://doi.org/10.4230/LIPIcs.SoCG.2019.55), SoCG 2019, Lemma 2.
12. W. Crawley-Boevey. [Decomposition of pointwise finite-dimensional persistence modules](https://arxiv.org/abs/1210.0819).
13. U. Bauer, M. Lesnick. [Induced Matchings and the Algebraic Stability of Persistence Barcodes](https://arxiv.org/abs/1311.3681).
14. J. Luo, G. Henselman-Petrusek. [Interval Decomposition of Persistence Modules over a Principal Ideal Domain](https://arxiv.org/abs/2310.07971).
15. constantterm/gln. [SteinbergConverse/StatementPart02.lean](https://github.com/constantterm/gln/blob/2e2c0bfdd88ec0fd0bc137d3b503558aeb2d7474/AutomorphicForms/GeneralLinear/NumberFields/AutomorphicForms/SteinbergConverse/StatementPart02.lean#L38-L52), 2e2c0bf, lines 38–52.
