# Explaining and defending the completed study

## What we built

A native Objective-C/C harness compiles MIL graphs through the private ANE interface, loads them, writes FP16 inputs to shared IOSurface buffers, evaluates them with explicit completion checks, validates outputs, and records raw timings. Python code randomizes process-level experiments, analyzes valid observations, fits a small nonnegative latency model, selects eligible configurations, and generates benchmark figures. The private access conventions come from prior research; their discovery is not our contribution.

## The experiment in numbers

- 88 configurations, five fresh processes each: 440 attempts.
- 220 accepted processes covering 44 configurations; each has five valid repeats.
- 130 compilation failures and 90 numerical-validation failures, all retained.
- No missing attempts and no endpoint thermal exclusions.
- 20 warm-ups and 200 timed observations per timing boundary for accepted processes.
- 44,000 warm completed-workload durations and 44,000 end-to-end durations. These are not 88,000 independent experimental replicates.
- Four development shapes, two held-out main-study shapes, and two expansion/contraction shapes.

## What the strongest result means

Grouping four logical layers into each submitted graph reduces the number of host-visible submissions for a 16-layer workload from 16 to four. Across the six matched FP16 shapes, the median process-paired speedup is 4.97x. That improvement includes reduced submission/completion overhead and any compiler changes induced by grouping. We did not isolate a pure hardware scheduling or XPC cost.

Weight-only INT8 is much less consistently beneficial: the median matched speedup is 1.02x, with both wins and losses. It cannot be credited with the entire speedup of a configuration that also changes grouping.

## What the selector adds

The model is fitted only on development-shape latency. Numerical-validation results filter candidates, then predictions rank them. Test latency is consulted afterward for evaluation, not selection; a unit test verifies that changing test latencies cannot change the selected IDs.

At the 5% error budget:

- C=192, S=32: selected FP16/group 4, measured median end-to-end latency about 0.298 ms; 1.55% regret relative to the best eligible candidate. It is the same choice as the fixed FP16/group-4 heuristic.
- C=768, S=128: selected W8A16/group 4, measured median latency about 0.429 ms; zero regret within the measured set. It is 1.32x faster than fixed FP16/group 4 (process-paired 95% bootstrap interval about 1.27–1.37x).

The corresponding speedups over FP16/group 1 are about 7.43x and 5.90x. Most of that gain comes from grouping. Two held-out shapes are a small evaluation set, and absolute prediction error is still substantial: median 31.2%. The defensible claim is useful ranking on these cases, not universal prediction accuracy.

At the 1% budget neither held-out main-study shape has an eligible candidate—even the accepted FP16 execution differs too much from the FP32 reference on the stated validation patterns. The correct behavior is abstention, not returning an inaccurate fast configuration.

## Why half the attempts failed

The observed failures are repeatable, not random missing data:

- Distinct-weight group-16 graphs in the main/mapping studies failed compilation with invalid-model errors.
- Repeated-weight group-16 graphs at the tested memory sizes did compile and validate, so total layer count alone is not a universal explanation.
- W8A8 main and transfer conditions either failed compilation or exceeded a prespecified numerical-agreement tolerance. A smaller two-layer W8A8 hardware diagnostic passed.

We have not isolated an underlying hardware prohibition or a universal compiler limit. The weight-file representation, compiler lowering, activation approximation, and rounding behavior remain possible contributors. Changing the acceptance tolerance retrospectively to improve the success rate would invalidate the original protocol; the collected dataset retains the original thresholds.

## Why we do not claim an SRAM size or energy advantage

There are no valid matched repeated-versus-distinct latency pairs in the memory ablation, because the distinct-weight conditions failed compilation. There are also no direct memory-controller traffic measurements. Timing alone cannot identify a physical SRAM capacity. Likewise, no power/energy measurements or CPU/GPU performance comparison was collected. Those claims would exceed the evidence.

## Fast demo

```sh
python3 scripts/recommend.py results/full/analysis/summary.json --channels 768 --positions 128 --budget .05
```

The cached demonstration should select W8A16/group 4. Changing the budget to `.01` produces an explicit abstention. Neither command fabricates or reruns hardware measurements. A live `--execute` demonstration is available from normal macOS Terminal and saves a separate new result.
