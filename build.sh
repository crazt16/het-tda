#!/bin/sh
# HET 엔진(libhet.so)과 대표 사이클·코체인 축약·정수 비틀림(libhetcyc.so)을 빌드합니다. g++ (C++17) 필요.
set -e
cd "$(dirname "$0")/het"
g++ -O3 -march=native -std=c++17 -pthread -shared -fPIC -o libhet.so het.cpp fph.cpp
g++ -O3 -march=native -std=c++17 -pthread -shared -fPIC -o libhetcyc.so cyc.cpp coch.cpp ztor.cpp stop_fast.cpp peel.cpp
echo "built het/libhet.so het/libhetcyc.so"
