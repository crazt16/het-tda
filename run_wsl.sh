#!/bin/bash
# START_WINDOWS.bat 이 WSL 안에서 부르는 스크립트: 필요한 것을 설치하고, 빌드하고, 웹앱을 띄웁니다.
set -e
trap 'echo; echo "[!] 오류가 나서 멈췄습니다 (줄 $LINENO). 위 메시지를 그대로 보내 주세요."' ERR
SRC="$(cd "$(dirname "$0")" && pwd)"
DST="$HOME/.hettda_app"

need=""
command -v g++ >/dev/null 2>&1 || need="$need g++"
command -v python3 >/dev/null 2>&1 || need="$need python3"
python3 -c "import numpy" >/dev/null 2>&1 || need="$need python3-numpy"
python3 -c "import scipy" >/dev/null 2>&1 || need="$need python3-scipy"
if [ -n "$need" ]; then
  echo "처음 실행: 필요한 프로그램을 설치합니다 ($need )."
  echo "비밀번호를 물으면 Ubuntu를 설치할 때 정한 비밀번호를 입력하세요 (입력해도 화면에 보이지 않습니다)."
  SUDO=sudo
  [ "$(id -u)" = "0" ] && SUDO=""
  $SUDO apt-get update -y
  $SUDO apt-get install -y $need
fi

# 프로그램을 WSL 안으로 복사 (Windows 폴더에서 바로 돌리면 느림). 빌드한 엔진은 소스가 바뀌지 않으면 그대로 둡니다.
mkdir -p "$DST"
for d in het hettda examples tests; do mkdir -p "$DST/$d"; cp -ru "$SRC/$d/." "$DST/$d/"; done
cp -u "$SRC/build.sh" "$SRC/README.md" "$DST/"
cd "$DST"
if [ ! -f het/libhet.so ] || [ ! -f het/libhetcyc.so ] || [ het/het.cpp -nt het/libhet.so ] || [ het/fph.cpp -nt het/libhet.so ] || [ het/cyc.cpp -nt het/libhetcyc.so ]; then
  echo "엔진을 빌드합니다 (처음 한 번, 1~2분)…"
  sh build.sh
fi

LOG="$(mktemp)"
python3 -u -m hettda serve --no-browser > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT INT TERM
URL=""
for i in $(seq 1 100); do
  URL="$(grep -o 'http://[^ ]*' "$LOG" | head -1 || true)"
  [ -n "$URL" ] && break
  kill -0 $PID 2>/dev/null || { cat "$LOG"; echo "서버를 시작하지 못했습니다."; exit 1; }
  sleep 0.1
done
echo
echo "HET TDA 가 실행 중입니다:  $URL"
echo "브라우저가 열리지 않으면 위 주소를 직접 입력하세요.  이 창을 닫으면 종료됩니다."
(explorer.exe "$URL" >/dev/null 2>&1 || cmd.exe /c start "" "$URL" >/dev/null 2>&1 || true)
wait $PID
