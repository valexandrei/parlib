#pragma once
// Header-only helpers on top of the thread pool: parallel_for and a sum reduction.
#include "parlib/thread_pool.h"

#include <cstddef>
#include <vector>

namespace parlib {

    // f(lo, hi) is called on disjoint chunks covering [begin, end).
    template <class F>
    void parallel_for(ThreadPool* p, std::size_t begin, std::size_t end,
                      std::size_t grain, const F& f) {
        pool_run(p,
                 [](void* c, std::size_t, std::size_t lo, std::size_t hi) {
                     (*static_cast<const F*>(c))(lo, hi);
                 },
                 const_cast<F*>(&f), begin, end, grain);
    }

    // f(tid, lo, hi): same, but also receives the worker id in [0, pool_size).
    template <class F>
    void parallel_for_tid(ThreadPool* p, std::size_t begin, std::size_t end,
                          std::size_t grain, const F& f) {
        pool_run(p,
                 [](void* c, std::size_t tid, std::size_t lo, std::size_t hi) {
                     (*static_cast<const F*>(c))(tid, lo, hi);
                 },
                 const_cast<F*>(&f), begin, end, grain);
    }

    // Sum of a[0..n), accumulated in Acc (long long by default, so int inputs do not overflow).
    // Per-worker partial sums are padded to a cache line (no false sharing).
    // Note: the summation order varies between runs, so floating-point results can differ
    // in the last bits. Integers are exact.
    template <class T, class Acc = long long>
    Acc reduce_sum_pool(ThreadPool* p, const T* a, std::size_t n, std::size_t grain = 0) {
        struct alignas(64) Slot { Acc v; };
        std::vector<Slot> part(pool_size(p), Slot{Acc{}});
        parallel_for_tid(p, 0, n, grain, [&](std::size_t tid, std::size_t lo, std::size_t hi) {
            Acc s{};
            for (std::size_t i = lo; i < hi; ++i) s += a[i];
            part[tid].v += s;
        });
        Acc total{};
        for (const Slot& s : part) total += s.v;
        return total;
    }

} // namespace parlib