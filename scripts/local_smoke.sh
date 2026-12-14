#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh scripts/build.sh
./build/ane_probe > results/probe_local.json
./build/ane_bench configs/smoke.json results/smoke_local.json
python3 -c 'import json; d=json.load(open("results/smoke_local.json")); print("Status:", d["status"]); print("Numerical validation:",d.get("correctness_pass")); print("Warm median (ms):",d.get("median_kernel_ms")); print("End-to-end median (ms):",d.get("median_end_to_end_ms"))'
