# parlib

Biblioteca de algoritmi paralelizabili in C++ (stil procedural), cu benchmark propriu si teste.

## Build

    cmake -S . -B build
    cmake --build build -j
    ctest --test-dir build --output-on-failure

## Benchmark

    ./build/bench --sizes 1e6,1e7,1e8 --threads 1,2,4,8 --runs 10 --out results/reduce.csv

## Status

- [x] reduce (seq + OpenMP)
