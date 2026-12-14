#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
xcrun clang -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-incompatible-pointer-types -fobjc-arc -framework Foundation -framework IOSurface -framework Accelerate src/ane_bench.m -o build/ane_bench
xcrun clang -O2 -Wall -Wextra -Wno-incompatible-pointer-types -fobjc-arc -framework Foundation -framework IOSurface src/probe.m -o build/ane_probe
./build/ane_bench --self-test
