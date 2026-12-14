# Research interface provenance

The Objective-C private API names, IOSurface execution sequence, and MIL weight-blob conventions in `src/ane_bench.m` were informed by the public `maderix/ANE` research implementation, specifically `bridge/ane_bridge.m` and `ane_int8_bench.m`:

- https://github.com/maderix/ANE
- https://github.com/maderix/ANE/blob/main/bridge/ane_bridge.m
- https://github.com/maderix/ANE/blob/main/ane_int8_bench.m

The experiment harness is a project-specific implementation. Changes include deterministic matched weights and inputs, FP32 and quantization-aware references, bounded activation chains, stable per-layer quantization boundaries across graph groupings, per-request return checks, IOSurface completion locks, padded tensor I/O, four validation patterns, post-timing validation, randomized fresh-process orchestration, and explicit failure recording. The analysis, configuration selector, tests, and report pipeline were implemented for this course project. This attribution does not claim that reverse-engineering the private interface is original work by the report authors.

The upstream research implementation is MIT-licensed. Its notice is reproduced below for the interface conventions and any adapted portions.

## MIT License

Copyright (c) 2026 maderix

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Runtime and analysis dependencies

Native reference calculations use Apple's Accelerate framework. Plotting uses Matplotlib; the independent solver comparison uses NumPy and SciPy. These libraries are not vendored and retain their upstream licenses.
