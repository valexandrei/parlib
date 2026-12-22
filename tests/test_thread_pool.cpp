#include "parlib/bfs.h"
#include "parlib/matmul.h"
#include "parlib/parallel_for.h"
#include "parlib/pool_algos.h"
#include "parlib/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <numeric>
#include <chrono>
#include <random>
#include <thread>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

using namespace parlib;

// Every index is processed exactly once, tid always in range.
static void test_coverage() {
    const std::size_t threads[] = {1, 2, 3, 4, 8};
    const std::size_t sizes[] = {0, 1, 7, 1000, 100003};
    const std::size_t grains[] = {0, 1, 13, 5000};
    for (std::size_t t : threads) {
        ThreadPool* p = pool_create(t);
        CHECK(pool_size(p) == t);
        for (std::size_t n : sizes)
            for (std::size_t g : grains) {
                std::unique_ptr<std::atomic<int>[]> hits(new std::atomic<int>[n + 1]());
                std::atomic<bool> bad_tid{false};
                parallel_for_tid(p, 0, n, g, [&](std::size_t tid, std::size_t lo, std::size_t hi) {
                    if (tid >= t) bad_tid = true;
                    for (std::size_t i = lo; i < hi; ++i) hits[i].fetch_add(1);
                });
                bool ok = !bad_tid;
                for (std::size_t i = 0; i < n; ++i) ok = ok && hits[i].load() == 1;
                CHECK(ok);
            }
        pool_destroy(p);
    }
}

// Non-zero begin offset.
static void test_offset() {
    ThreadPool* p = pool_create(4);
    std::vector<int> v(1000, 0);
    parallel_for(p, 100, 900, 7, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) v[i] = 1;
    });
    long long s = std::accumulate(v.begin(), v.end(), 0LL);
    CHECK(s == 800 && v[99] == 0 && v[100] == 1 && v[899] == 1 && v[900] == 0);
    pool_destroy(p);
}

// Many consecutive jobs on the same pool (stress for lost wake-ups / races).
static void test_reuse() {
    ThreadPool* p = pool_create(6);
    std::atomic<long long> total{0};
    for (int r = 0; r < 5000; ++r)
        parallel_for(p, 0, 64, 4, [&](std::size_t lo, std::size_t hi) {
            total.fetch_add((long long)(hi - lo));
        });
    CHECK(total.load() == 5000LL * 64);
    pool_destroy(p);
}

// Idle workers go to sleep between jobs and must wake up again.
static void test_sleep_wake() {
    ThreadPool* p = pool_create(4);
    std::atomic<long long> total{0};
    for (int r = 0; r < 5; ++r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));  // longer than the idle spin
        parallel_for(p, 0, 1000, 10, [&](std::size_t lo, std::size_t hi) {
            total.fetch_add((long long)(hi - lo));
        });
    }
    CHECK(total.load() == 5000);
    pool_destroy(p);
}

static void test_reduce() {
    std::vector<long long> a(1000003);
    std::iota(a.begin(), a.end(), 1LL);
    const long long expect = std::accumulate(a.begin(), a.end(), 0LL);
    for (std::size_t t : {1u, 2u, 5u, 12u}) {
        ThreadPool* p = pool_create(t);
        CHECK(reduce_sum_pool(p, a.data(), a.size()) == expect);
        CHECK(reduce_sum_pool(p, a.data(), (std::size_t)0) == 0);
        CHECK(reduce_sum_pool(p, a.data(), (std::size_t)1) == 1);
        pool_destroy(p);
    }
    // int input: accumulation must not overflow int
    std::vector<int> b(3000000, 1000);
    ThreadPool* p = pool_create(4);
    CHECK(reduce_sum_pool(p, b.data(), b.size()) == 3000000000LL);
    pool_destroy(p);
}

// ---- nested fork-join: fib with spawn/wait at every level
struct FibArg {
    ThreadPool* p;
    int n;
    long long res;
};
static void fib_task(void* a);
static long long fib(ThreadPool* p, int n) {
    if (n < 12) {
        long long x = 0, y = 1;
        for (int i = 0; i < n; ++i) { long long t = x + y; x = y; y = t; }
        return x;
    }
    TaskGroup g;
    FibArg right{p, n - 2, 0};
    group_spawn(p, &g, fib_task, &right);
    long long l = fib(p, n - 1);
    group_wait(p, &g);
    return l + right.res;
}
static void fib_task(void* a) {
    FibArg* f = static_cast<FibArg*>(a);
    f->res = fib(f->p, f->n);
}
static void fib_root(void* a) { fib_task(a); }

static void test_nested() {
    for (std::size_t t : {1u, 2u, 4u, 8u}) {
        ThreadPool* p = pool_create(t);
        pool_stats_reset(p);
        FibArg f{p, 30, 0};
        pool_invoke(p, fib_root, &f);
        CHECK(f.res == 832040);
        const PoolStats st = pool_stats(p);
        CHECK(st.executed > 0);
        CHECK(pool_worker_id() == -1);   // guard restored the thread state
        pool_destroy(p);
    }
}

// parallel_for nested inside a parallel_for
static void test_nested_for() {
    ThreadPool* p = pool_create(4);
    std::atomic<long long> total{0};
    parallel_for(p, 0, 50, 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            parallel_for(p, 0, 200, 8, [&](std::size_t a, std::size_t b) {
                total.fetch_add((long long)(b - a));
            });
    });
    CHECK(total.load() == 50LL * 200);
    pool_destroy(p);
}

// group_spawn outside the pool falls back to inline execution
static void inc_task(void* a) { ++*static_cast<int*>(a); }
static void test_inline_fallback() {
    ThreadPool* p = pool_create(3);
    TaskGroup g;
    int x = 0;
    group_spawn(p, &g, inc_task, &x);
    group_wait(p, &g);
    CHECK(x == 1);
    pool_destroy(p);
}

static void test_scan() {
    std::mt19937 rng(1);
    for (std::size_t t : {1u, 2u, 3u, 8u}) {
        ThreadPool* p = pool_create(t);
        for (std::size_t n : {(std::size_t)0, (std::size_t)1, (std::size_t)5, (std::size_t)1000, (std::size_t)200003}) {
            std::vector<int> a(n);
            for (int& v : a) v = (int)(rng() % 2001) - 1000;
            std::vector<long long> ref(n), got(n, -1);
            long long acc = 0;
            for (std::size_t i = 0; i < n; ++i) { acc += a[i]; ref[i] = acc; }
            scan_inclusive_pool(a.data(), got.data(), n, p);
            CHECK(ref == got);
        }
        pool_destroy(p);
    }
}

static void test_msort() {
    std::mt19937 rng(7);
    for (std::size_t t : {1u, 2u, 4u, 8u}) {
        ThreadPool* p = pool_create(t);
        for (std::size_t n : {(std::size_t)0, (std::size_t)1, (std::size_t)2, (std::size_t)100, (std::size_t)8192,
                              (std::size_t)8193, (std::size_t)100003, (std::size_t)(1u << 20)}) {
            for (int kind = 0; kind < 3; ++kind) {   // random, already sorted, many duplicates
                std::vector<int> a(n);
                for (std::size_t i = 0; i < n; ++i)
                    a[i] = kind == 0 ? (int)rng() : kind == 1 ? (int)i : (int)(rng() % 10);
                std::vector<int> ref = a, tmp(n);
                std::sort(ref.begin(), ref.end());
                msort_pool(a.data(), tmp.data(), n, p);
                CHECK(a == ref);
            }
        }
        pool_destroy(p);
    }
}


static void test_matmul() {
    std::mt19937 rng(3);
    for (std::size_t t : {1u, 2u, 4u, 7u}) {
        ThreadPool* p = pool_create(t);
        for (std::size_t n : {(std::size_t)1, (std::size_t)5, (std::size_t)16, (std::size_t)64, (std::size_t)100,
                              (std::size_t)130}) {
            std::vector<double> A(n * n), B(n * n), ref(n * n), c1(n * n, -7.0), c2(n * n, -7.0);
            for (double& x : A) x = (double)(rng() % 4);
            for (double& x : B) x = (double)(rng() % 4);
            matmul_naive_seq(A.data(), B.data(), ref.data(), n);
            matmul_naive_pool(A.data(), B.data(), c1.data(), n, p);
            matmul_blocked_pool(A.data(), B.data(), c2.data(), n, p);
            CHECK(c1 == ref);   // small integers: sums are exact, so equality is exact
            CHECK(c2 == ref);
        }
        pool_destroy(p);
    }
}

static void test_bfs() {
    for (std::size_t t : {1u, 2u, 4u, 8u}) {
        ThreadPool* p = pool_create(t);
        for (int n : {1, 2, 10, 1000, 60000}) {
            for (std::size_t epv : {(std::size_t)0, (std::size_t)1, (std::size_t)4}) {
                Graph g = graph_random(n, (std::size_t)n * epv, 12345u);
                std::vector<int> ref((std::size_t)n, -2), got((std::size_t)n, -3);
                bfs_seq(g, 0, ref.data());
                bfs_pool(g, 0, got.data(), p);
                CHECK(ref == got);
            }
        }
        pool_destroy(p);
    }
}

int main() {
    test_coverage();
    test_offset();
    test_reuse();
    test_sleep_wake();
    test_reduce();
    test_nested();
    test_nested_for();
    test_inline_fallback();
    test_scan();
    test_msort();
    test_matmul();
    test_bfs();
    if (failures == 0) std::puts("test_thread_pool: OK");
    return failures == 0 ? 0 : 1;
}