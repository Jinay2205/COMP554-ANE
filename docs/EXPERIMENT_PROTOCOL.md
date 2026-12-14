# Frozen measurement protocol

This protocol records the experimental choices and acceptance rules used for the saved campaign. No ANE timing result is inferred from a blog, a CPU simulation, or a failed operation.

## Workloads

The primary workload is a fixed-length sequence of square linear transformations and tanh activations. Weights are deterministic independent uniform samples in `[-sqrt(3/C), sqrt(3/C)]` from a fixed xorshift generator. Random validation inputs are half-rounded bounded uniform values. A second square-kernel mapping implements the same transformation using reshapes plus matrix multiplication. A feed-forward-style workload alternates expansion to `2C` and contraction to `C`, with tanh after each transformation. It is a synthetic architecture workload, not a trained transformer or a task-accuracy benchmark.

The full main study uses four development shapes `(C,S) = (128,16), (256,64), (512,16), (1024,64)` and two entirely held-out shapes `(192,32), (768,128)`. Depth is 16; graph groups contain 1, 4, or 16 logical layers. Precision modes are FP16, W8A16, and W8A8. Memory, operation-mapping, and expansion/contraction ablations are separate experiments. The full design contains 88 configurations and five independent native processes per configuration, for 440 planned attempts. The pilot uses a smaller 24-configuration design and one process per configuration, so it cannot support process-level confidence intervals.

All precision modes derive from the same original weights and inputs for each shape. Weight quantization is symmetric per-tensor with half-rounded scale `max(abs(W))/127`, nearest-even rounding, and signed INT8 clipping. Activation quantization follows every logical tanh layer, including the last layer, with a fixed half-rounded `1/127` scale justified by tanh's bound. It remains at the same logical boundary for every graph grouping. External I/O is FP16 in every mode; W8A8 denotes internal quantize/dequantize graph operations, not proof that the silicon uses native integer MACs.

Rows in FP16 IOSurface buffers are padded to 64 bytes; logical positions are recorded separately. Grouped graphs share their output/input IOSurface directly between submissions. Shape and quantization transformations are part of the generated graphs and their cost is not silently subtracted.

## Validation

Before timing, every configuration is evaluated on bounded random values, zeros, a signed ramp, and large alternating signed values. Comparisons use (1) FP32 weights and arithmetic as the original-computation reference and (2) encoded/dequantized weights and per-layer FP16/quantization rounding as an implementation reference. The CPU reference uses Accelerate `cblas_sgemm`. Layout tests include an independently worked rectangular matrix multiplication. Validation tolerance against the implementation reference is relative L2 error <= 3% **and** maximum absolute error <= 0.02, with finite outputs required. The maximum error against the original computation across all four patterns controls the selector's 1% and 5% budgets. This is a numerical error budget on these inputs, not a model/task-accuracy guarantee. A post-timing reference check must also pass.

## Timing boundaries

Each submitted graph must return success. An output IOSurface lock/unlock is completed after each evaluation. The warm workload timing includes every submission and completion lock needed to execute the fixed logical workload. The end-to-end timing additionally includes input writes/FP32-to-FP16 packing and output FP16-to-FP32 reads. The two boundaries are measured in alternating order. Each process uses 20 warm-ups and 200 observations of each boundary in the full profile. Compilation, loading, and weight preparation are timed separately. System compiler caches are **not** purged; compilation timing must not be described as a guaranteed cold-cache measurement.

Process launch, compilation, validation, model fitting, and model-selection search are offline costs, excluded from warm inference latency and reported separately where measured. No claim of energy or power efficiency is supported by this timing-only experiment.

## Replication and exclusion

Each configuration is run in five fresh native processes. Configuration order is independently shuffled within each repeat using seed 554; the same weights/inputs make process repeats comparable. Raw inner observations are retained but are not treated as independent process replicates. Summary latency is the median of the per-process medians. Paired speedup confidence intervals resample process-level ratios using repeat IDs; no interval is reported for one process. P95 uses pooled observations as a descriptive tail statistic, not an independent-replicate confidence bound.

Failed compilation, loading, evaluation, numerical validation, timeouts, crashes, and missing files are retained as failures or missing observations. Failed operations are never given a latency or interpreted as fast execution. Processes with serious or critical macOS thermal state at the beginning or end are excluded before analysis (states 2 and 3); other slow runs are retained. Power mode and thermal observations are recorded. Complete temperature/frequency histories are unavailable, so short transient thermal effects remain a limitation.

## Configuration selector

Models are fitted separately for each supported precision mode using development shapes only. The surrogate is `a*dispatches + b*max(useful_GFLOP, r*estimated_logical_MiB) + c`, with nonnegative coefficients. Ratio selection uses leave-one-development-shape-out validation. The byte estimate includes encoded weights and host-visible activation boundaries; it is a logical proxy, not measured physical traffic. Whole held-out shapes, including every precision/grouping variant and process repeat, are excluded from training.

At deployment, a numerical-validation cache filters eligible configurations before latency prediction ranks them. Thus the selector is correctness-informed, not a predictor of quantization accuracy for arbitrary new weights. Held-out latency is not consulted when choosing. Evaluation compares with a fixed FP16/group-1 baseline and the best measured eligible candidate from the declared set. Regret is `selected latency / best eligible latency - 1`. Unsupported and excluded configurations reduce the candidate set and are disclosed. The tool refuses a new shape with no validated candidate instead of claiming an accuracy guarantee.

## Scope and integrity

Only the observed Apple M5/16-GB/macOS build is the measurement platform. M4 results from the readings are prior work, not M5 measurements. This study does not measure physical SRAM capacity, native integer arithmetic width, CPU/GPU/ANE energy, language-model training, or public Core ML placement. The private interface was informed by prior MIT-licensed research; project-specific harness and analysis changes are identified in `THIRD_PARTY_NOTICES.md`. Synthetic fixtures exist only inside unit tests and are never included in `results/full` or in measured performance results.
