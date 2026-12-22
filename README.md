# parlib

[![CI](https://github.com/valexandrei/parlib/actions/workflows/ci.yml/badge.svg)](https://github.com/valexandrei/parlib/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A library of parallelizable algorithms in plain procedural C++ (no classes), with a custom benchmark
harness and correctness tests. The goal is to measure, honestly, **when and how much** parallelism
helps on large inputs, and to document where it does not.

> **Status:** `reduce`, `scan`, merge sort, matrix multiplication and BFS are implemented with
> sequential, OpenMP and custom thread pool versions, with tests and benchmarks. See the
> [results](#results), the [conclusions](#conclusions)
> and the [roadmap](#roadmap).

## Features

- Sequential reference, OpenMP version and thread pool version of each algorithm
- Custom work-stealing thread pool with nested fork-join and `parallel_for`
- Correctness tests against the sequential version: edge cases, sizes that do not divide evenly
  among threads, several thread counts
- Benchmark executable with fixed-seed data, warm-up, repeated runs and detailed statistics
- Strong scaling (fixed input, varying threads) and weak scaling (input grows with threads)
- Derived metrics: speedup, parallel efficiency, processed GB/s, and algorithm-specific rates
  (GFLOP/s for matrix multiplication, MTEPS for BFS)
- A metadata file next to every result (compiler, OpenMP version, CPU, cores, affinity variables)
- Plot script for speedup, efficiency, time vs. input size and bandwidth
- CI on GitHub Actions: build and test with GCC and Clang, plus a ThreadSanitizer run for the
  thread pool

## Algorithms

| Algorithm | Sequential | OpenMP | Thread pool | Tests | Benchmark |
|-----------|:----------:|:------:|:-----------:|:-----:|:---------:|
| `reduce` (sum) | yes | yes | yes | yes | yes |
| `scan` (prefix sum) | yes | yes | yes | yes | yes |
| merge sort | yes | yes (tasks) | | yes | yes |
| merge sort with parallel merge | yes | yes (tasks) | yes | yes | yes |
| matrix multiplication (naive, blocked) | yes | yes | yes | yes | yes |
| BFS (level-synchronous) | yes | yes | yes | yes | yes |

Notes on the less obvious ones:

- **Merge sort** (`msort_omp`) sorts the two halves in parallel with OpenMP tasks, but the merge
  step is sequential.
- **Merge sort with parallel merge** (`msort_omp_pm`) also parallelizes the merge: the larger run is
  split at its middle, the matching position in the other run is found by binary search, and the two
  halves are merged as independent tasks.
- **Matrix multiplication** works on square `n x n` matrices of `double`. The naive version uses the
  i-j-k loop order; the blocked version computes 64x64 tiles, each owned by a single thread.
- **BFS** works on graphs in CSR format. Each level is processed in parallel, and a vertex is claimed
  with an atomic test-and-set so it is added to the next frontier only once.

- **Thread pool** (`thread_pool.h`) gives each worker its own deque; idle workers steal tasks from
  the others, and tasks can spawn and wait for subtasks.

## Project layout

```
.
├── include/parlib/    public headers (one per algorithm)
├── src/               implementations (sequential + parallel)
├── tests/             correctness tests
├── benchmarks/        benchmark harness and CLI
├── scripts/           plotting script for benchmark CSVs
├── gui/               optional Tkinter front-end for the benchmark
├── docs/              benchmarking notes (BENCHMARKING.md)
├── results/           benchmark output
├── .github/workflows/ CI configuration
└── CMakeLists.txt
```

### Optional GUI

A small Tkinter front-end builds the `bench` command line (algorithm, sizes, thread counts,
scaling mode, OpenMP binding) and runs it. It only launches the C++ executable and shows its output;
all timing still happens inside the C++ program.

    python gui/bench_gui.py

Requires Python 3 with Tkinter. `matplotlib` is needed for the plot button.

## Building

Requirements: CMake 3.16+, a C++17 compiler with OpenMP support (GCC or Clang).

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The default build type is `Release` (`-O3`). Benchmarking a Debug build is meaningless, and the
benchmark prints a warning when it detects one.

**Windows:** works with MinGW (the one bundled with CLion) or WSL. The CMake file passes the OpenMP
flags to the linker explicitly, which MinGW needs. MSVC is not supported, because the BFS uses
`omp atomic capture`, which needs OpenMP 3.1 or newer.

**CLion:** open the project folder and create a `Release` CMake profile (CLion only creates `Debug`
by default). Run the `test_*` and `bench` targets with the Release profile selected, and set
the working directory of `bench` to the project root. Run with the plain Run button, not the debugger.

## Running the benchmark

```bash
./build/bench --algo reduce --sizes 1e5,1e6,1e7,1e8 --threads auto --runs 10 \
              --out results/reduce.csv --physical-cores 6 --cpu "CPU name"
```

| Option | Meaning |
|--------|---------|
| `--algo` | algorithm to benchmark (see the list below), or `all` |
| `--sizes` | comma-separated input sizes (scientific notation allowed) |
| `--threads` | comma-separated thread counts, or `auto` (1, 2, 4, ... up to the logical maximum) |
| `--runs` | measured runs per configuration |
| `--out` | output CSV path (a `.meta.txt` file is written next to it) |
| `--scaling` | `strong` (default) or `weak` |
| `--physical-cores` | physical core count, used to mark the limit on the plots |
| `--cpu` | CPU name, recorded in the metadata |
| `--max-mem-mb` | skip configurations that would need more memory than this |

Available algorithms:

| `--algo` | Compares |
|----------|----------|
| `reduce`, `scan` | sequential vs. OpenMP |
| `sort` | own sequential merge sort vs. OpenMP merge sort |
| `sort_vs_std` | `std::sort` vs. OpenMP merge sort |
| `msort` | sequential vs. OpenMP merge sort (`src/msort.cpp`) |
| `msort_pm` | sequential merge sort vs. merge sort with parallel merge |
| `msort_pm_vs_std` | `std::sort` vs. merge sort with parallel merge |
| `matmul` | naive sequential vs. naive OpenMP |
| `matmul_blocked` | blocked sequential vs. blocked OpenMP |
| `matmul_blocked_vs_naive` | naive sequential vs. blocked OpenMP (total gain) |
| `bfs` | sequential vs. parallel BFS |
| `reduce_pool`, `scan_pool`, `bfs_pool` | sequential vs. thread pool |
| `msort_pool`, `msort_pool_vs_std` | merge sort or `std::sort` vs. thread pool merge sort |
| `matmul_pool`, `matmul_blocked_pool` | sequential vs. thread pool, same variant |
| `matmul_blocked_pool_vs_naive` | naive sequential vs. blocked thread pool |

How `--sizes` is interpreted for the newer algorithms:

- `matmul*`: `n = N * N`, the number of elements in one matrix (`1e6` means 1000x1000, `4e6` means
  2000x2000). Use `strong` scaling only, since the work grows as `N^3`, not linearly with `n`.
- `bfs`: `n` is the number of vertices; the graph is random with `4 * n` undirected edges
  (average degree 8).

The CSV has two extra columns at the end, `rate` and `rate_unit` (GFLOP/s for matrix multiplication,
MTEPS for BFS); they are empty for the other algorithms.

Run `./build/bench --help` for the full list. More details are in
[`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

Plots are generated from the CSV (requires `matplotlib`):

```bash
pip install matplotlib
python scripts/plot.py results/reduce.csv
```

Python is used only to draw graphs from the CSV. All timing happens inside the C++ program.

### Methodology

- Input data is generated in memory with a **fixed seed**, so runs are reproducible.
- Warm-up runs are executed and discarded before timing.
- Each configuration is run several times; the **median** is reported with mean, min, max and
  standard deviation to show how noisy the measurement is.
- The parallel result is **checked against the sequential result** before it is timed. For `scan`,
  the sorting algorithms, matrix multiplication and BFS this is a checksum over sampled positions;
  full correctness is covered by the tests.
- Data generation and buffer allocation are excluded from the timing. For the sorting algorithms, the
  copy of the input (the algorithm sorts a copy) is included, equally for all variants.
- Only the algorithm call is timed: data generation and allocation are excluded.
- Timing uses `std::chrono::steady_clock` inside the C++ program.
- Hardware and toolchain details are saved in the metadata file, since absolute times are only
  meaningful for a specific configuration.

## Results

Measured on one machine: Intel Core i7-8750H (6 cores, 12 threads), Windows, GCC 13.1.0, Release
build, on AC power. Raw CSVs and metadata are in [`results/`](results/). Times are medians.

### Merge sort: speedup over sequential

| Elements | Threads | `msort` (OpenMP) | `msort_pm` (OpenMP) | `msort_pool` |
|----------|--------:|-----------------:|--------------------:|-------------:|
| 1e6 | 4 | 2.30x | 2.28x | 3.44x |
| 1e6 | 12 | 4.60x | 4.36x | 6.61x |
| 1e7 | 4 | 2.24x | 2.19x | 3.31x |
| 1e7 | 12 | 4.49x | 4.08x | 5.67x |

The thread pool version was the fastest in all four cases.

### Matrix multiplication, 1000x1000 (ms)

| Variant | 1 thread | 4 threads | 8 threads | 12 threads |
|---------|---------:|----------:|----------:|-----------:|
| naive, OpenMP | 1924 | 585 | 516 | 848 |
| naive, pool | 1695 | 460 | 418 | 775 |
| blocked, OpenMP | 324 | 101 | 76 | 64 |
| blocked, pool | 315 | 95 | 71 | 70 |

Blocking alone is about 5x faster than the naive version on one thread. The naive version gets
slower from 8 to 12 threads, probably because hyper-threads compete for the same caches. The naive
sequential baseline varied between 1.70 s and 1.94 s across runs, so small differences between
OpenMP and the pool are not significant there.

### BFS, 12 threads

| Vertices | OpenMP: ms (speedup) | Pool: ms (speedup) |
|----------|---------------------:|-------------------:|
| 1e6 | 43 (2.76x) | 28 (3.55x) |
| 1e7 | 657 (3.04x) | 551 (2.89x) |

Speedup is relative to the sequential run in the same benchmark. That baseline differed by about 20%
between the two runs, so at 1e7 there is no clear winner.

### reduce and scan, 1e7 elements

- `reduce` peaks at about 2.2-2.3x in both versions, consistent with a memory bandwidth limit.
- Neither parallel `scan` beats the sequential one. At 12 threads: sequential 7.6 ms, OpenMP 8.9 ms,
  pool 8.8 ms.

## Conclusions

These describe how the parallel versions behaved on the machine above. Other hardware and compilers
may behave differently.

| Algorithm | Behavior | Likely limit |
|-----------|----------|--------------|
| `reduce` | modest gain, about 2.2x at 1e7 | memory bandwidth |
| `scan` | no gain over sequential | extra pass and memory bandwidth |
| merge sort | good gain, best with the thread pool (5.7-6.6x) | merging and memory traffic |
| matrix multiplication, naive | scales up to 8 threads, then gets slower | cache misses |
| matrix multiplication, blocked | scales up to 8-12 threads (about 4.6-5x) | 6 physical cores |
| BFS | about 3x at 12 threads | overhead of the parallel version |

- **More threads is not always faster.** Past the 6 physical cores the gains are small for most
  algorithms, and naive matrix multiplication loses a lot at 12 threads.
- **The sequential algorithm matters as much as the thread count.** Blocked matrix multiplication is
  about 5x faster than the naive one on a single thread, and about 26x faster with 12 threads.
- **Compare against a strong baseline.** `std::sort` is faster than the merge sort used here on one
  thread. Against `std::sort`, the best speedup at 12 threads drops to 4.2-4.7x (thread pool) and
  2.5-3.6x (OpenMP).
- **A parallel merge did not help by itself in OpenMP.** `msort_pm` was no faster than `msort`, which
  merges sequentially at each node. The thread pool merge sort, which also merges in parallel, was
  clearly faster. The cause of the difference has not been profiled.
- **Parallel BFS pays an overhead first.** On one thread it is slower than the sequential BFS
  (speedup 0.56-0.72x), so it needs several threads just to break even.
- **OpenMP and the custom pool are close** for `scan`, `reduce` at 1e7 and matrix multiplication.
  The pool is clearly ahead in merge sort.
- **Very short runs are unreliable.** At 1e6 elements `reduce` and `scan` finish in under 1 ms, so
  their speedups are mostly affected by overhead and noise.

## Notes on expected behavior

- `reduce` does very little work per element, so it is usually **limited by memory bandwidth**, not
  by the CPU. Speedup is expected to flatten before the thread count reaches the core count, and the
  GB/s figure shows this directly.
- On small inputs the thread start-up overhead can make the parallel version **slower** than the
  sequential one. The time-vs-size plot shows the crossover point.
- Using more threads than physical cores (hyper-threading) rarely gives linear gains.
- The two-pass parallel `scan` reads its input twice (16 B/element instead of 12 B), so it is expected
  to be memory-bound and to scale much worse than `reduce`.
- The plain OpenMP merge sort (`msort_omp`) uses a sequential final merge, which limits its
  scalability (Amdahl's law). `msort_omp_pm` uses a parallel merge to target that bottleneck, but
  merge sort is still largely memory-bound, so do not expect linear speedup.
- Matrix multiplication is reported in GFLOP/s. The naive version is cache-bound (it walks `B` by
  columns); the blocked version should be much faster even sequentially, so parallel speedup is most
  meaningful when compared against the same variant.
- BFS is level-synchronous and reported in MTEPS. It scales poorly on graphs with few levels or small
  frontiers, where the cost of synchronizing every level dominates.

## Roadmap

- [x] Project skeleton: CMake, tests, CI
- [x] `reduce` (sequential + OpenMP)
- [x] Benchmark harness with strong/weak scaling, statistics and plots
- [x] `scan` (prefix sum)
- [x] Merge sort (sequential + OpenMP tasks)
- [x] Optional Tkinter GUI for the benchmark
- [x] Matrix multiplication (naive, blocked, parallel)
- [x] Parallel merge for the merge sort, compared with `std::sort`
- [x] Parallel BFS
- [x] Custom `parallel_for` and thread pool, compared with OpenMP
- [x] ThreadSanitizer run in CI
- [x] Published results on the author's machine (Intel Core i7-8750H, GCC 13.1.0)

## License

Released under the [MIT License](LICENSE).
