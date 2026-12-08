#!/bin/sh
# macOS / Linux: ./start.sh
cd "$(dirname "$0")"
python3 -c "import numpy, scipy" 2>/dev/null || python3 -m pip install --user numpy scipy
exec python3 -m hettda serve
