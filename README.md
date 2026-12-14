# parlib

[![CI](https://github.com/valexandrei/parlib/actions/workflows/ci.yml/badge.svg)](https://github.com/valexandrei/parlib/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A library of parallelizable algorithms in plain procedural C++ (no classes), with a custom benchmark
harness and correctness tests. The goal is to measure, honestly, **when and how much** parallelism
helps on large inputs, and to document where it does not.

> **Status:** work in progress. `reduce`, `scan` and a merge sort are implemented end to end
> (sequential + OpenMP, tests, benchmark, CI). The benchmark supports strong and weak scaling and
> plotting. More algorithms are planned, see the [roadmap](#roadmap).

## Features

- Sequential reference and OpenMP version of each algorithm, with a uniform interface
- Correctness tests against the sequential version: edge cases, sizes that do not divide evenly
  among threads, several thread counts
- Benchmark executable with fixed-seed data, warm-up, repeated runs and detailed statistics
- Strong scaling (fixed input, varying threads) and weak scaling (input grows with threads)
- Derived metrics: speedup, parallel efficiency, processed GB/s
- A metadata file next to every result (compiler, OpenMP version, CPU, cores, affinity variables)
- Plot script for speedup, efficiency, time vs. input size and bandwidth
- CI on GitHub Actions: build and test with GCC and Clang

## Algorithms

| Algorithm | Sequential | OpenMP | Tests | Benchmark |
|-----------|:----------:|:------:|:-----:|:---------:|
| `reduce` (sum) | yes | yes | yes | yes |
| `scan` (prefix sum) | yes | yes | yes | yes |
| merge sort | yes | yes (tasks) | yes | yes |
| matrix multiplication | planned | planned | | |
| parallel BFS | planned | planned | | |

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
flags to the linker explicitly, which MinGW needs.

**CLion:** open the project folder and create a `Release` CMake profile (CLion only creates `Debug`
by default). Run the `test_reduce` and `bench` targets with the Release profile selected, and set
the working directory of `bench` to the project root. Run with the plain Run button, not the debugger.

## Running the benchmark

```bash
./build/bench --algo reduce --sizes 1e5,1e6,1e7,1e8 --threads auto --runs 10 \
              --out results/reduce.csv --physical-cores 6 --cpu "CPU name"
```

| Option | Meaning |
|--------|---------|
| `--algo` | algorithm to benchmark |
| `--sizes` | comma-separated input sizes (scientific notation allowed) |
| `--threads` | comma-separated thread counts, or `auto` (1, 2, 4, ... up to the logical maximum) |
| `--runs` | measured runs per configuration |
| `--out` | output CSV path (a `.meta.txt` file is written next to it) |
| `--scaling` | `strong` (default) or `weak` |
| `--physical-cores` | physical core count, used to mark the limit on the plots |
| `--cpu` | CPU name, recorded in the metadata |
| `--max-mem-mb` | skip configurations that would need more memory than this |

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
- The parallel result is **checked against the sequential result** before it is timed. For `scan` and
  `sort` this is a checksum over sampled positions; full correctness is covered by the tests.
- Data generation and buffer allocation are excluded from the timing. For `sort`, the copy of the
  input (the algorithm sorts a copy) is included, equally for all variants.
- Only the algorithm call is timed: data generation and allocation are excluded.
- Timing uses `std::chrono::steady_clock` inside the C++ program.
- Hardware and toolchain details are saved in the metadata file, since absolute times are only
  meaningful for a specific configuration.

## Results

Benchmark results are not included in the repository yet. Output generated on the author's machine is
intentionally not committed for now. To get numbers for your own hardware, build in Release and run
the command above.

## Notes on expected behavior

- `reduce` does very little work per element, so it is usually **limited by memory bandwidth**, not
  by the CPU. Speedup is expected to flatten before the thread count reaches the core count, and the
  GB/s figure shows this directly.
- On small inputs the thread start-up overhead can make the parallel version **slower** than the
  sequential one. The time-vs-size plot shows the crossover point.
- Using more threads than physical cores (hyper-threading) rarely gives linear gains.
- The two-pass parallel `scan` reads its input twice (16 B/element instead of 12 B), so it is expected
  to be memory-bound and to scale much worse than `reduce`.
- The OpenMP merge sort uses a sequential final merge, which limits its scalability (Amdahl's law).
  A parallel merge is planned.

## Roadmap

- [x] Project skeleton: CMake, tests, CI
- [x] `reduce` (sequential + OpenMP)
- [x] Benchmark harness with strong/weak scaling, statistics and plots
- [x] `scan` (prefix sum)
- [x] Merge sort (sequential + OpenMP tasks)
- [x] Optional Tkinter GUI for the benchmark
- [ ] Matrix multiplication (naive, blocked, parallel)
- [ ] Parallel merge for the merge sort, compared with `std::sort`
- [ ] Parallel BFS
- [ ] Custom `parallel_for` and thread pool, compared with OpenMP
- [ ] ThreadSanitizer run in CI
- [ ] Published results on several machines and compilers

## License

Released under the [MIT License](LICENSE).
