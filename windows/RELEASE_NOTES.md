HET TDA for Windows (engine: HET v55)

**이번 판에서 새로 생긴 것 (v55.1)**

- 웹앱에 **구조** 탭이 생겼습니다. 구멍 수(베티 수)가 같아도 모양이 다른 경우를 가르는 도구 여섯 가지입니다: cup 곱,
  cup-length, Steenrod 제곱 Sqᵏ, 삼중 Massey 곱, 점마다의 국소 호몰로지(특이점·경계 찾기), 방향성(w1).
  예를 들어 토러스와 클라인 병은 베티 수가 같지만, 클라인 병만 Sq¹ ≠ 0이고 방향이 뒤집히는 고리가 있습니다.
- 예제 네 개를 더했습니다: 클라인 병, 뫼비우스 띠, 평면을 뚫는 직선, 회전 SO(3).
- 같은 도구를 명령줄(`--cup-length`, `--steenrod`, `--massey`, `--local`, `--orientation`)과 파이썬에서도 씁니다.

**한국어**

1. 아래 `HET-TDA-windows.zip`을 받아 압축을 모두 풉니다 (오른쪽 클릭 → 압축 풀기).
2. 풀린 `HET-TDA` 폴더에서 `HET-TDA.bat`을 더블클릭하면 브라우저가 열립니다.
3. 끝낼 때는 검은 창을 닫습니다.

- 설치할 것이 없습니다. 파이썬과 엔진이 압축 파일 안에 들어 있습니다. 64비트 Windows 10/11용입니다.
- Windows가 "PC 보호" 창을 띄우면 "추가 정보 → 실행"을 누르세요. 코드 서명을 하지 않은 파일이라 뜨는 경고입니다.
- 분석은 이 컴퓨터 안에서만 하고, 데이터는 밖으로 나가지 않습니다.

**English**

New in v55.1: a **Structure** tab in the web app with six tools that tell apart shapes with the same Betti numbers:
cup products, cup-length, Steenrod squares Sq^k, triple Massey products, per-point local homology (finds singular points
and boundaries) and orientability (w1). For example, the torus and the Klein bottle have the same Betti numbers, but only
the Klein bottle has Sq¹ ≠ 0 and an orientation-reversing loop. Four new examples (Klein bottle, Möbius band, a plane
pierced by a line, SO(3)). The same tools are in the command line and the Python API.

1. Download `HET-TDA-windows.zip` below and extract all files (right-click → Extract All).
2. Double-click `HET-TDA.bat` in the extracted `HET-TDA` folder. Your browser opens.
3. Close the black window to quit.

- Nothing to install: Python and the engine are inside the zip. For 64-bit Windows 10/11.
- If Windows shows "Windows protected your PC", choose More info → Run anyway. The file is not code-signed.
- The analysis runs on your computer only; your data never leaves it.
