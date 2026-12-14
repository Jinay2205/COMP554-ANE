#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh scripts/build.sh
python3 scripts/check_hardware.py
