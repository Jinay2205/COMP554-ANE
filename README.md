<p align="center">
  <img src="assets/banner.svg" alt="Hacking the Apple Neural Engine — Apple M5 benchmark" width="100%">
</p>

<p align="center">
  <img alt="Native runtime" src="https://img.shields.io/badge/runtime-Objective--C-147D92?style=flat-square">
  <img alt="Analysis" src="https://img.shields.io/badge/analysis-Python-3776AB?style=flat-square">
  <img alt="Measured platform" src="https://img.shields.io/badge/measured%20platform-Apple%20M5-25354A?style=flat-square">
  <img alt="Raw attempts" src="https://img.shields.io/badge/raw%20attempts-440-167D64?style=flat-square">
  <img alt="Validation gate" src="https://img.shields.io/badge/timings-correctness%20gated-167D64?style=flat-square">
</p>

<p align="center">
  <strong>A native benchmark and configuration selector for Apple's Neural Engine.</strong><br>
  Explore how graph boundaries and numerical representation affect completed execution.<br>
  Every accepted timing is backed by numerical validation. Every failed attempt is retained.
</p>

<p align="center">
  <a href="#measured-results">Results</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#start-with-the-saved-data">Quick start</a> ·
  <a href="#run-on-apple-silicon">Hardware runs</a> ·
  <a href="#repository-map">Code map</a>
</p>

## Measured results

| Question | Observed result | What it establishes |
| :--- | :--- | :--- |
| Does grouping help? | **4.97×** median speedup for FP16, group 4 vs. group 1 | Group boundaries matter for these six matched shapes. |
| Does weight-only INT8 help? | **1.02×** median matched speedup; range **0.72–1.73×** | Representation benefits depend on the workload and grouping. |
| Does the selector choose well? | **0–1.55%** regret on two held-out shapes at a 5% error budget | Useful ranking within the measured, validated candidate set. |
| Does it beat fixed FP16/group 4? | Same choice on one shape; **1.32×** faster on the other | Grouping and model-guided representation selection have separate benefits. |

**Recorded platform:** base Apple M5 · 16 GiB memory · 10 CPU cores · macOS 27.0.1 (build 26A434). Collection completed December 12, 2026. No M4 measurements are included.

<details>
<summary><strong>Full campaign accounting</strong></summary>

| Workload family | Configurations | Attempts | Accepted | Compile/load failures | Numerical failures |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Main linear chains | 54 | 270 | 120 | 90 | 60 |
| Operation mapping | 8 | 40 | 20 | 20 | 0 |
| Weight reuse | 8 | 40 | 20 | 20 | 0 |
| Expansion/contraction | 18 | 90 | 60 | 0 | 30 |
| **Total** | **88** | **440** | **220** | **130** | **90** |

There are **44 accepted configurations**, each with five fresh-process repeats. All repeats agree on configuration pass/fail status. There are no missing attempts or endpoint thermal exclusions.

Accepted records contain **88,000 inner durations** across warm and end-to-end timing boundaries. The statistical unit is the **process**, not an inner duration. Failed configurations receive no performance value.

</details>

## How it works

```mermaid
flowchart LR
    A["Deterministic workload<br/>shape · precision · grouping"] --> B["Native Objective-C runner<br/>MIL graphs + encoded weights"]
    B --> C["Private ANE runtime<br/>compile · load · evaluate"]
    C --> D{"Numerical validation<br/>FP32 + semantic references"}
    D -->|Pass| E["Completed execution timing<br/>warm + end-to-end"]
    D -->|Fail| F["Preserved failure record<br/>no accepted latency"]
    E --> G["Saved JSON evidence<br/>five process repeats"]
    F --> G
    G --> H["Offline analysis<br/>statistics + fitted models"]
    H --> I["Correctness-filtered selector<br/>rank eligible candidates"]
    style D fill:#103a37,color:#e8fff8,stroke:#54c9ae
    style I fill:#142f4d,color:#eef6ff,stroke:#70aef5
```

**The controlled comparison:** keep the logical computation fixed while changing the number of layers per submitted graph or the weight/activation representation. Graph grouping does not by itself establish hardware fusion, and INT8 encoding does not establish a native integer datapath.

**The validation gate:** four deterministic input patterns, finite outputs, semantic relative L2 error ≤3%, maximum absolute error ≤0.02, and a post-timing check. Separate 1% and 5% error budgets against the original FP32 computation determine selector eligibility. These budgets are numerical constraints, not trained-model accuracy guarantees.

## Start with the saved data

No accelerator execution is needed to inspect the recorded campaign. The analysis, audit, selector, and unit tests use the Python standard library.

```sh
# Verify identities, source/binary hashes, numerical checks and timing medians.
python3 scripts/audit_results.py results/full

# Recompute the analysis from the saved observations.
python3 scripts/analysis.py results/full

# Run the test suite.
python3 -m unittest discover -s tests -v
```

For plots and an independent solver comparison:

```sh
python3 -m pip install -r requirements-validation.txt
python3 scripts/figures.py results/full
python3 scripts/verify_solver.py results/full
```

The saved summaries are directly inspectable:

| Artifact | Contents |
| :--- | :--- |
| [`summary.json`](results/full/analysis/summary.json) | Accepted configurations, failure accounting, fitted models, selector evaluation |
| [`configurations.csv`](results/full/analysis/configurations.csv) | One row per accepted configuration, including median and pooled p95 |
| [`raw/`](results/full/raw/) | All 440 native-process records, including failures |
| [`manifest.json`](results/full/manifest.json) | Recorded design, execution order, source and executable hashes |
| [`CHECKSUMS.sha256`](results/full/CHECKSUMS.sha256) | Integrity hashes for the recorded campaign inputs and outputs |

## Try the selector

```sh
python3 scripts/recommend.py results/full/analysis/summary.json \
  --channels 768 --positions 128 --budget .05
```

For this recorded held-out shape, the selector chooses **W8A16 / group 4**. It uses development-only latency models and a separate numerical-validation cache. Test latency is used afterward to evaluate the choice; it is not read during selection.

```mermaid
flowchart LR
    A["Shape + error budget"] --> B{"Validated eligible candidate?"}
    B -->|Yes| C["Predict latency"] --> D["Return lowest predicted cost"]
    B -->|No| E["Abstain explicitly"]
    style E fill:#493620,color:#fff5df,stroke:#d6a95f
```

Changing the budget to `.01` produces an abstention for this shape. A new shape without cached numerical validation is also refused.

To execute the chosen configuration again from normal macOS Terminal, append `--execute results/selector_demo.json`. This saves a separate observation and leaves the original full campaign intact.

## Run on Apple Silicon

Native execution requires macOS, Apple Silicon, and Xcode Command Line Tools. The private runtime path was verified on the platform above; compatibility on other chip/OS combinations must be established locally. The restricted agent sandbox could inspect private classes but could not create IOSurfaces, so hardware runs were launched from normal Terminal.

**Inspect and audit the saved campaign before rebuilding.** The two small binaries in `build/` are the exact collected versions. Rebuilding replaces them; a different executable hash will fail the original campaign's provenance audit.

```sh
# Build the native runner and probe; runs eight native self-checks.
sh scripts/build.sh

# Check hardware access and run the smoke workload.
./build/ane_probe > results/probe_new.json
./build/ane_bench configs/smoke.json results/smoke_new.json

# Save new measurements separately from the original campaign.
caffeinate -i python3 scripts/run_experiments.py \
  --profile full --out results/reproduction

# Analyze the new campaign.
python3 scripts/analysis.py results/reproduction
```

The full profile schedules 88 configurations with five fresh processes each. `--profile pilot` is a smaller diagnostic design and is not equivalent to the full campaign. The orchestrator supports resuming compatible saved attempts and rejects incompatible source/binary versions.

## What the evidence leaves open

| Finding | Boundary of the claim |
| :--- | :--- |
| W8A8 passes a shallow diagnostic but fails the full study's checks | The numerical root cause is unresolved; rejected cases have no speedup. |
| All 20 repeated-weight group-16 attempts pass; distinct-weight counterparts fail compilation | Group 16 is not universally unavailable. Physical SRAM capacity remains unmeasured. |
| Two held-out shapes show small selection regret | Held-out median prediction errors are 29.0% for FP16 and 31.2% for W8A16; broad generalization is unestablished. |
| FP16/group 4 improves median latency | At (192,32), its 0.298 ms median coexists with a 1.560 ms pooled p95; tail behavior matters. |

No CPU/GPU performance comparison, energy measurement, public Core ML placement study, or trained-language-model evaluation is included.

## Repository map

```text
src/
  ane_bench.m            MIL generation, weight serialization, execution, validation
  probe.m                Hardware metadata and private-runtime capability probe
scripts/
  build.sh               Native compilation and arithmetic/blob self-checks
  run_experiments.py     Design, randomized repeats, logging, resume guards
  analysis.py            Process-level statistics, model fitting, held-out evaluation
  recommend.py           Correctness-filtered configuration selector
  audit_results.py       Independent dataset and provenance audit
  figures.py             Benchmark plots from accepted observations
  verify_solver.py       Independent SciPy solver comparison
  diagnose_local.sh      Eight-case hardware diagnostic suite
configs/                 Smoke-workload configuration
tests/                   Eleven Python tests, including held-out leakage checks
results/full/            Original measured campaign and derived numerical analysis
results/hardware_diagnostics/
                         Saved pre-campaign hardware diagnostics
build/ane_bench           Exact collection executable
build/ane_probe           Exact collection probe
```

The Python tests cover invalid-record exclusion, duplicate identities, process-level bootstrap behavior, nonnegative fitting, and selection independence from held-out latency. Eight native self-checks cover arithmetic, rounding, layout, FP16 round trips, and weight-blob metadata. The saved hardware diagnostics passed eight of eight cases. Independent SciPy predictions agree with the fitted development-data predictions to approximately **1.5 × 10⁻¹¹** relative difference.

## Authors and attribution

**Jinay Shah** · [js503@rice.edu](mailto:js503@rice.edu)  
**Maahi Patel** · [mp211@rice.edu](mailto:mp211@rice.edu)  
Rice University

The private-interface conventions were informed by [maderix/ANE](https://github.com/maderix/ANE). Apple's MILBlob storage definitions informed the weight writer. The project-specific harness, validation, orchestration, statistics, and selector build on that prior work; they do not claim discovery of the private interface. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and the upstream MIT notice.
