# Recorded experiment analysis (full)

Accepted processes: 220; valid configurations: 44; failures: 220; thermal exclusions: 0; missing attempts: 0.

All reported performance values require successful direct ANE execution and numerical validation. CPU-reference-only records never enter ANE results.

## Selector evaluation

| Split | Shape (C, S) | Budget | Choice | Speedup | Regret |
|---|---|---:|---|---:|---:|
| test | 192, 32 | 5% | fp16 g=4 | 7.429x | 1.55% |
| test | 768, 128 | 5% | w8a16 g=4 | 5.904x | 0.00% |
| transfer | 256, 64 | 1% | fp16 g=4 | 3.540x | 0.00% |
| transfer | 256, 64 | 5% | w8a16 g=4 | 4.090x | 0.00% |
| transfer | 512, 128 | 1% | fp16 g=4 | 2.714x | 0.00% |
| transfer | 512, 128 | 5% | w8a16 g=4 | 3.347x | 0.00% |
