// Adaptoare benchmark pentru algoritmii pe thread pool-ul propriu (work stealing).
// Se include in bench.cpp DUPA adaptoarele bfs (foloseste scan_buf, scan_checksum, sort_bufs,
// sort_checksum, mat_bufs, mat_checksum, bfs_bufs, bfs_checksum definite acolo) si INAINTE de registry().
#pragma once
#include "parlib/parallel_for.h"
#include "parlib/pool_algos.h"
#include "parlib/thread_pool.h"

// Un singur pool, refolosit intre apeluri. Se recreeaza doar cand se schimba numarul de
// thread-uri, adica in check() / warm-up, nu in zona masurata (run_algo apeleaza check()
// inainte de fiecare cronometrare).
static parlib::ThreadPool *bench_pool(int t) {
    struct Holder {
        parlib::ThreadPool *p = nullptr;
        int t = 0;
        ~Holder() { if (p) parlib::pool_destroy(p); }
    };
    static Holder h;
    if (!h.p || h.t != t) {
        if (h.p) parlib::pool_destroy(h.p);
        h.p = parlib::pool_create(t < 1 ? 1 : (size_t)t);
        h.t = t;
    }
    return h.p;
}

static int64_t reduce_pool_adapter(const int *a, size_t n, int t) {
    return (int64_t)parlib::reduce_sum_pool(bench_pool(t), a, n);
}

static int64_t scan_pool_adapter(const int *a, size_t n, int t) {
    std::vector<long long> &o = scan_buf(n);
    parlib::scan_inclusive_pool(a, o.data(), n, bench_pool(t));
    return scan_checksum(o.data(), n);
}

static int64_t msort_pool_adapter(const int *a, size_t n, int t) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    parlib::msort_pool(b.work.data(), b.tmp.data(), n, bench_pool(t));
    return sort_checksum(b.work.data(), n);
}

static int64_t matmul_naive_pool_adapter(const int *, size_t n, int t) {
    MatBufs &m = mat_bufs(n);
    parlib::matmul_naive_pool(m.A.data(), m.B.data(), m.C.data(), m.N, bench_pool(t));
    return mat_checksum(m.C.data(), m.N);
}

static int64_t matmul_blocked_pool_adapter(const int *, size_t n, int t) {
    MatBufs &m = mat_bufs(n);
    parlib::matmul_blocked_pool(m.A.data(), m.B.data(), m.C.data(), m.N, bench_pool(t));
    return mat_checksum(m.C.data(), m.N);
}

static int64_t bfs_pool_adapter(const int *, size_t n, int t) {
    if (n == 0) return 0;
    BfsBufs &b = bfs_bufs(n);
    parlib::bfs_pool(b.g, 0, b.dist.data(), bench_pool(t));
    return bfs_checksum(b.dist.data(), n);
}