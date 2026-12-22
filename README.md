# Parallel Matrix Multiplication Benchmark (C++17 / POSIX `pthreads`)

An Operating Systems benchmarking suite written in **C++17** using **POSIX Threads (`pthreads`)** to analyze multi-core parallelism, thread-pool synchronization, Linux CPU affinity, CPU cache hierarchy behavior, false sharing, and OS scheduler overhead.

Includes a **pure CLI benchmark engine**, **automated sweep & zero-dependency SVG chart scripts**, and a **decoupled local web dashboard** for live demos.

---

## Table of Contents

- [Features & OS Concepts Demonstrated](#features--os-concepts-demonstrated)
- [Architecture](#architecture)
- [Algorithms Implemented](#algorithms-implemented)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [CLI Usage](#cli-usage)
- [Interactive Web Dashboard (GUI)](#interactive-web-dashboard-gui)
- [Running Full Benchmarks & Generating Plots](#running-full-benchmarks--generating-plots)
- [Measured Results (Intel Core i7-6820HQ)](#measured-results-intel-core-i7-6820hq)
- [Hardware Counter Profiling with `perf`](#hardware-counter-profiling-with-perf)
- [Benchmarking Methodology](#benchmarking-methodology)
- [License](#license)

---

## Features & OS Concepts Demonstrated

| OS / Systems Concept | How This Project Implements & Measures It |
| :--- | :--- |
| **POSIX Thread Lifecycle** | Direct `pthread_create` / `pthread_join` per run compared against a persistent `ThreadPool` to quantify thread creation/teardown overhead. |
| **Mutex & Condition Variables** | Custom producer–consumer `ThreadPool` built with `pthread_mutex_t` and `pthread_cond_t` (`work_cv_` + `done_cv_`) dynamically dispatching cache-blocked tiles. |
| **Linux CPU Topology & Affinity** | Reads `/sys/devices/system/cpu/cpu*/topology/core_id` to apply `pthread_setaffinity_np` with three policies: `none` (Linux CFS), `physical` (distinct cores first), and `packed` (SMT/Hyper-Threading siblings first). |
| **Memory Hierarchy & Cache Tiling** | 64-byte cache-line aligned contiguous matrices (`std::aligned_alloc(64, ...)`) with configurable $B \times B$ cache blocking tuned to L1d/L2/L3 sizes. |
| **Cache Coherency & False Sharing** | Dedicated `pthread_false_sharing` kernel interleaving column ownership across threads so cores repeatedly invalidate the same 64-byte cache line (MESI ping-pong). |
| **OS Scheduler Telemetry** | Captures wall time via `clock_gettime(CLOCK_MONOTONIC)` alongside `getrusage(RUSAGE_SELF)` user/system CPU time, voluntary & involuntary context switches (`ru_nvcsw`, `ru_nivcsw`), and minor page faults (`ru_minflt`). |
| **Numerical Correctness** | Deterministic seeded RNG (`std::mt19937_64`) and built-in `--verify` mode checking every element against a verified reference implementation. |

---

## Architecture

To ensure GUI rendering never skews timing or OS context-switch measurements, the C++ benchmark binary is strictly headless. The web dashboard runs the compiled binary as an isolated, serialized subprocess and visualizes its JSON/CSV output:

```text
┌──────────────────────────────────────────────────────────────────────┐
│                     Thin Local Web Dashboard (gui/)                  │
│   gui/index.html (Offline Canvas Charts) ◄──► gui/server.py (HTTP)   │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ isolated subprocess (--json)
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│                Pure C++17 / pthreads Engine (build/matmul_bench)     │
│  ┌──────────────┐  ┌───────────────────┐  ┌───────────────────────┐  │
│  │ Matrix (64B) │  │ 8 Compute Kernels │  │ Linux Sysfs Topology  │  │
│  │ + Verifier   │  │ + Pthread Pool    │  │ + pthread_setaffinity │  │
│  └──────────────┘  └───────────────────┘  └───────────────────────┘  │
│                clock_gettime(CLOCK_MONOTONIC) + getrusage()          │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ --csv
                                  ▼
         scripts/run_benchmarks.sh ──► results/benchmark.csv
                                                │
                                                ▼
         scripts/plot_results.py   ──► results/plots/*.svg
```

---

## Algorithms Implemented

1. **`seq_naive`** — Classic `i-j-k` sequential triple loop (stride-$N$ cache misses on matrix $B$).
2. **`seq_ikj`** — Cache-friendly `i-k-j` loop with unit-stride access across rows of $B$ and $C$, enabling AVX2/FMA auto-vectorization.
3. **`seq_tiled`** — L1/L2 cache-blocked sequential multiplication using configurable tile size $B$.
4. **`pthread_naive`** — Row-striped `pthread_create`/`pthread_join` running the naive `i-j-k` loop.
5. **`pthread_ikj`** — Row-striped `pthreads` with cache-friendly `i-k-j` inner loop.
6. **`pthread_tiled`** — Row-band parallel `pthreads` combined with cache blocking ($B \times B$ tiles).
7. **`pthread_pool`** — Persistent POSIX `ThreadPool` (`pthread_mutex_t` + `pthread_cond_t`) dynamically scheduling cache-blocked tile tasks across trials without thread recreation overhead.
8. **`pthread_false_sharing`** — Cyclic column-interleaved ownership (`j = tid, tid + T, ...`) exposing severe 64-byte cache-line contention across cores while computing the exact same matrix product.

---

## Project Structure

```text
parallel_matrix_multiplication_benchmark/
├── CMakeLists.txt              # C++17 Release build (-O3 -march=native -pthread)
├── Makefile                    # Convenience targets: build, verify, benchmark, plots, gui
├── LICENSE                     # MIT License
├── README.md
├── include/
│   ├── matrix.hpp              # 64-byte aligned contiguous matrix & verifier
│   ├── sys_info.hpp            # Linux CPU topology detection & pthread affinity helpers
│   ├── thread_pool.hpp         # Persistent pthread pool (mutex + condvar)
│   ├── kernels.hpp             # All 8 sequential & pthread multiplication kernels
│   └── benchmark.hpp           # High-res timers, getrusage() telemetry, CSV/JSON formatters
├── src/
│   ├── main.cpp                # CLI entry point
│   ├── matrix.cpp
│   ├── sys_info.cpp
│   ├── thread_pool.cpp
│   ├── kernels.cpp
│   └── benchmark.cpp
├── scripts/
│   ├── run_benchmarks.sh       # Automated 5-experiment benchmark suite (--quick or full)
│   └── plot_results.py         # Zero-dependency SVG report chart generator
├── gui/
│   ├── server.py               # Zero-dependency local HTTP wrapper for matmul_bench
│   └── index.html              # Interactive dark-mode dashboard with PNG/CSV export
└── results/
    ├── benchmark.csv           # Measured benchmark dataset
    └── plots/                  # Generated SVG charts
```

---

## Quick Start

### Prerequisites
- Linux (x86_64 recommended for sysfs CPU topology & `pthread_setaffinity_np`)
- `g++` (C++17) and `cmake` ($\ge$ 3.16) + `make`
- Python 3 (standard library only — **no `pip` packages required**)

### Build & Verify All 8 Kernels

```bash
make build
make verify
```

`make verify` compiles the optimized binary and validates every sequential and parallel kernel on a non-power-of-two matrix (`193 × 193`, `6` threads, `B = 32`) against the reference implementation, checking $\max |C_{ij} - C^{\text{ref}}_{ij}| < 10^{-7}$.

---

## CLI Usage

```bash
./build/matmul_bench [options]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--algo <name>` | `pthread_tiled` | Kernel name (`--list-algos` to list all 8) |
| `--size <N>` | `512` | Square matrix dimension $N \times N$ (`1..16384`) |
| `--threads <T>` | `4` | POSIX worker thread count (`1..256`) |
| `--block <B>` | `32` | Tile dimension $B \times B$ for tiled kernels |
| `--affinity <policy>` | `none` | `none` (Linux CFS), `physical` (cores first), `packed` (SMT siblings) |
| `--warmup <W>` | `1` | Warm-up runs before timing |
| `--trials <K>` | `5` | Timed trials (reports median, mean, min, max, stddev) |
| `--verify` | off | Verify output matrix accuracy against reference |
| `--csv` / `--csv-header` | off | Emit machine-readable CSV row |
| `--json` | off | Emit JSON payload (used by the web GUI) |
| `--sysinfo` | off | Print detected CPU model, cores, caches, and topology |

### Example Commands

```bash
# Inspect detected CPU topology and cache hierarchy
./build/matmul_bench --sysinfo

# Benchmark 1024x1024 tiled pthreads on 4 physical cores with verification
./build/matmul_bench --algo pthread_tiled --size 1024 --threads 4 --block 32 --affinity physical --trials 5 --verify

# Compare thread pool vs. spawn-per-run on small matrices
./build/matmul_bench --algo pthread_tiled --size 128 --threads 4 --trials 15
./build/matmul_bench --algo pthread_pool  --size 128 --threads 4 --trials 15

# Demonstrate false sharing vs. cache-friendly row striping
./build/matmul_bench --algo pthread_ikj           --size 512 --threads 4 --affinity physical
./build/matmul_bench --algo pthread_false_sharing --size 512 --threads 4 --affinity physical
```

---

## Interactive Web Dashboard (GUI)

Launch the decoupled local dashboard for interactive demos and presentations:

```bash
make gui
# Then open http://127.0.0.1:8765 in your browser
```

Dashboard capabilities:
- **One-click Viva Presets:** Thread Scaling (`1..32`), All 8 Kernels Showdown, CPU Affinity (`none` vs. `physical` vs. `packed`), and False Sharing comparison.
- **Load Saved Data:** Inspect `results/benchmark.csv` directly in the browser.
- **Live Offline Charts:** High-DPI Canvas plots for Throughput (GFLOPS), Speedup, Parallel Efficiency (%), and OS Context Switches, with vertical hardware markers at physical core and logical SMT boundaries.
- **Export:** Download results as CSV or save individual charts as PNG images for slides/reports.

---

## Running Full Benchmarks & Generating Plots

```bash
# Fast ~30-second sweep (great for testing)
make quick-benchmark
make plots

# Full report-grade sweep (N up to 2048, 5 trials per config)
make benchmark
make plots
```

Charts are written to `results/plots/` as crisp vector SVGs (requiring zero external Python dependencies).

---

## Measured Results (Intel Core i7-6820HQ)

Measured on the target test machine:
- **CPU:** Intel Core i7-6820HQ @ 2.70 GHz (4 physical cores / 8 logical threads, AVX2 + FMA)
- **Caches:** L1d = 32 KiB/core, L2 = 256 KiB/core, L3 = 8 MiB shared
- **RAM:** 16 GiB DDR4
- **Compiler:** `g++ 16.2.1` (`-O3 -march=native -pthread`)

### 1. Algorithm & Cache Optimization Progression ($N = 1024$, 3 matrices = 24 MiB > 8 MiB L3)

| Algorithm | Threads | Median Time (ms) | Throughput (GFLOPS) | Speedup vs. `seq_naive` |
| :--- | :---: | :---: | :---: | :---: |
| `seq_naive` (`i-j-k`) | 1 | 4460.33 | 0.48 | 1.0× |
| `seq_ikj` (`i-k-j`) | 1 | 312.09 | 6.88 | 14.3× |
| `seq_tiled` ($B=32$) | 1 | 229.65 | 9.35 | 19.4× |
| `pthread_ikj` | 4 | 76.80 | 27.96 | 58.1× |
| `pthread_tiled` ($B=32$) | 4 | 64.77 | 33.16 | 68.9× |
| **`pthread_pool` ($B=32$)** | **4** | **63.88** | **33.62** | **69.8×** |

![Throughput Across Algorithms & Matrix Sizes](results/plots/02_gflops_vs_matrix_size.svg)

### 2. Thread Scaling, Hyper-Threading & Oversubscription ($N = 512$)

- **1 → 4 threads:** Near-linear scaling across the 4 physical Skylake cores (`pthread_ikj`: 11.17 → 35.12 GFLOPS; `pthread_tiled`: 9.45 → 32.33 GFLOPS).
- **4 → 8 threads (SMT):** Modest additional throughput (up to **41.84 GFLOPS** on `pthread_ikj`) with lower parallel efficiency because Hyper-Threads share each core's FMA execution units and 32 KiB L1d cache.
- **16 → 32 threads (Oversubscription):** Throughput stalls or regresses while OS context switches climb sharply.
- **False Sharing (`pthread_false_sharing`):** Adding a second thread makes execution **1.9× slower** than 1 thread (73.97 ms → 140.06 ms) due to 64-byte cache-line invalidation traffic across cores.

![Thread Scaling Speedup](results/plots/01_thread_scaling_speedup.svg)

![Parallel Efficiency](results/plots/03_parallel_efficiency.svg)

![OS Context Switches](results/plots/03b_os_context_switches.svg)

### 3. CPU Affinity: Physical Cores vs. Packed SMT Siblings ($N = 512$, `pthread_tiled`)

| Threads | `physical` (Distinct Cores First) | `packed` (SMT Siblings First) | Gain from Physical Pinning |
| :---: | :---: | :---: | :---: |
| 2 | 17.13 ms (15.67 GFLOPS) | 25.86 ms (10.38 GFLOPS) | **+51.0%** |
| 4 | 8.66 ms (30.99 GFLOPS) | 12.85 ms (20.90 GFLOPS) | **+48.3%** |
| 8 | 7.65 ms (35.08 GFLOPS) | 8.68 ms (30.94 GFLOPS) | **+13.4%** |

![CPU Affinity Policy Comparison](results/plots/05_cpu_affinity_comparison.svg)

### 4. Cache Tile Size & Thread Pool Overhead

- **L1d Cache Sweet Spot:** Three $32 \times 32$ `double` tiles occupy $3 \times 32^2 \times 8\text{ B} = 24\text{ KiB}$, fitting inside each core's 32 KiB L1d cache (`30.41 GFLOPS` at $B=32$ vs. `26.51 GFLOPS` at $B=64$ when tiles spill to L2).
- **Thread Pool Overhead Elimination:** On $N=64$ ($T=4$), reusing persistent worker threads via `pthread_pool` cuts median latency from **0.11 ms** (`pthread_tiled`) down to **0.04 ms** (**2.6× faster**).

![Cache Tile Size Sensitivity](results/plots/04_tile_size_sensitivity.svg)

![Thread Pool vs Spawn Overhead](results/plots/06_thread_pool_vs_spawn.svg)

---

## Hardware Counter Profiling with `perf`

On Linux with `perf` installed, you can collect hardware cache-miss and IPC counters directly alongside the benchmark binary:

```bash
perf stat -e cycles,instructions,L1-dcache-load-misses,LLC-load-misses,context-switches \
  ./build/matmul_bench --algo seq_naive --size 512 --trials 3

perf stat -e cycles,instructions,L1-dcache-load-misses,LLC-load-misses,context-switches \
  ./build/matmul_bench --algo pthread_tiled --size 512 --threads 4 --block 32 --affinity physical --trials 3
```

---

## Benchmarking Methodology

- **Metrics:**
  - Throughput: $\text{GFLOPS} = \frac{2N^3}{t_{\text{median}} \times 10^9}$
  - Speedup: $S(T) = \frac{T_1}{T_p}$
  - Parallel Efficiency: $E(T) = \frac{S(T)}{T} \times 100\%$
- **Stability:** Each run performs warm-up passes before measuring multiple timed trials and reports the **median** (resistant to OS background spikes) alongside mean, min, max, and standard deviation.
- **Laptop Thermal Tip:** On mobile CPUs like the 45 W i7-6820HQ, plug in AC power, close background browsers, and run the full suite (`make benchmark`) which adds a short cooldown pause between large $N \ge 1024$ runs to minimize Turbo Boost thermal throttling.

---

## License

Released under the [MIT License](LICENSE).
