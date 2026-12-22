#pragma once
// Algorithms built on the work-stealing pool (counterparts of the OpenMP versions).
// reduce_sum_pool lives in parallel_for.h.
#include "parlib/thread_pool.h"

#include <cstddef>

struct Graph;  // defined in parlib/bfs.h

namespace parlib {

    // Inclusive prefix sum, two passes over blocks: out[i] = a[0] + ... + a[i].
    void scan_inclusive_pool(const int* a, long long* out, std::size_t n, ThreadPool* p);

    // Merge sort with nested tasks and a parallel merge (co-ranking by binary search).
    // Sorts a[0..n) in place; tmp is a scratch buffer of n ints. Leaves use msort_seq.
    void msort_pool(int* a, int* tmp, std::size_t n, ThreadPool* p);

    // C = A * B, square n x n, row-major. C is fully overwritten.
    // naive: classic i-j-k loops, parallel over rows.
    // blocked: row tasks of 16 rows, 64x64 tiles over k and j, i-k-j order inside a tile.
    void matmul_naive_pool(const double* A, const double* B, double* C, std::size_t n, ThreadPool* p);
    void matmul_blocked_pool(const double* A, const double* B, double* C, std::size_t n, ThreadPool* p);

    // Level-synchronous BFS from src. dist[v] = distance in edges, or -1 if unreachable.
    // Vertices are claimed with an atomic compare-and-swap on dist; every worker collects its
    // part of the next frontier in a private vector.
    void bfs_pool(const Graph& g, int src, int* dist, ThreadPool* p);

} // namespace parlib