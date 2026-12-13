set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
if ! .venv/bin/python -c 'import serial, numpy, matplotlib' 2>/dev/null; then
  .venv/bin/python -m pip install pyserial==3.5 numpy==1.26.4 matplotlib==3.9.4
fi
.venv/bin/python record.py "$@"
