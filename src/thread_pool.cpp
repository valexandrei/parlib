#include "parlib/thread_pool.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace parlib {

namespace {

struct Task {
    TaskFn fn;
    void* arg;
    TaskGroup* group;
};

// One deque per worker, protected by a mutex: the owner pushes/pops at the back (LIFO,
// cache friendly), thieves take from the front (FIFO, the oldest and biggest tasks).
struct WorkerSlot {
    std::mutex m;
    std::deque<Task> q;
    std::atomic<std::size_t> executed{0};
    std::atomic<std::size_t> steals{0};
    char pad[64];  // keep neighbouring slots off the same cache line
};

thread_local ThreadPool* tls_pool = nullptr;
thread_local int tls_id = -1;
thread_local std::uint32_t tls_rng = 2463534242u;

constexpr int kIdleSpins = 200;  // yields before an idle worker goes to sleep

inline std::uint32_t xorshift32() {
    std::uint32_t x = tls_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return tls_rng = x;
}

} // namespace

struct ThreadPool {
    std::size_t n = 1;
    std::vector<std::unique_ptr<WorkerSlot>> slots;
    std::vector<std::thread> threads;

    std::mutex sleep_m;
    std::condition_variable sleep_cv;
    std::atomic<std::size_t> sleepers{0};
    // Upper bound of the number of queued tasks: incremented BEFORE the push and
    // decremented AFTER the pop, so "queued == 0" really means "nothing to take".
    std::atomic<std::ptrdiff_t> queued{0};
    std::atomic<bool> stop{false};
};

namespace {

void push_task(ThreadPool* p, int id, const Task& t) {
    p->queued.fetch_add(1);  // seq_cst: pairs with the sleepers check below
    {
        std::lock_guard<std::mutex> lk(p->slots[(std::size_t)id]->m);
        p->slots[(std::size_t)id]->q.push_back(t);
    }
    if (p->sleepers.load() > 0) {
        // Take the mutex so the notify cannot slip between a sleeper's predicate
        // check and its wait (lost wake-up).
        { std::lock_guard<std::mutex> lk(p->sleep_m); }
        p->sleep_cv.notify_one();
    }
}

bool pop_local(ThreadPool* p, int id, Task& out) {
    WorkerSlot& s = *p->slots[(std::size_t)id];
    std::lock_guard<std::mutex> lk(s.m);
    if (s.q.empty()) return false;
    out = s.q.back();
    s.q.pop_back();
    p->queued.fetch_sub(1);
    return true;
}

bool steal(ThreadPool* p, int id, Task& out) {
    const std::size_t n = p->n;
    const std::size_t start = xorshift32() % n;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t v = (start + i) % n;
        if (v == (std::size_t)id) continue;
        WorkerSlot& s = *p->slots[v];
        std::lock_guard<std::mutex> lk(s.m);
        if (s.q.empty()) continue;
        out = s.q.front();
        s.q.pop_front();
        p->queued.fetch_sub(1);
        p->slots[(std::size_t)id]->steals.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

bool find_task(ThreadPool* p, int id, Task& out) {
    if (p->queued.load(std::memory_order_relaxed) <= 0) return false;  // cheap early out
    return pop_local(p, id, out) || steal(p, id, out);
}

void run_task(ThreadPool* p, int id, const Task& t) {
    TaskGroup* g = t.group;
    t.fn(t.arg);
    p->slots[(std::size_t)id]->executed.fetch_add(1, std::memory_order_relaxed);
    // After this the waiter may destroy the group: do not touch g or t.arg again.
    if (g) g->pending.fetch_sub(1, std::memory_order_release);
}

void worker_main(ThreadPool* p, int id) {
    tls_pool = p;
    tls_id = id;
    tls_rng ^= (std::uint32_t)id * 2654435761u + 1u;
    int idle = 0;
    while (!p->stop.load(std::memory_order_acquire)) {
        Task t;
        if (find_task(p, id, t)) {
            run_task(p, id, t);
            idle = 0;
            continue;
        }
        if (++idle < kIdleSpins) {
            std::this_thread::yield();
            continue;
        }
        std::unique_lock<std::mutex> lk(p->sleep_m);
        p->sleepers.fetch_add(1);
        p->sleep_cv.wait(lk, [&] { return p->stop.load() || p->queued.load() > 0; });
        p->sleepers.fetch_sub(1);
        idle = 0;
    }
}

struct InvokeGuard {  // marks the calling thread as worker 0, restores on exit
    ThreadPool* prev_pool = tls_pool;
    int prev_id = tls_id;
    explicit InvokeGuard(ThreadPool* p) { tls_pool = p; tls_id = 0; }
    ~InvokeGuard() { tls_pool = prev_pool; tls_id = prev_id; }
};

} // namespace

ThreadPool* pool_create(std::size_t num_threads) {
    if (num_threads == 0) {
        num_threads = std::thread::hardware_concurrency();
        if (num_threads == 0) num_threads = 1;
    }
    ThreadPool* p = new ThreadPool;
    p->n = num_threads;
    p->slots.reserve(num_threads);
    for (std::size_t i = 0; i < num_threads; ++i) p->slots.emplace_back(new WorkerSlot);
    p->threads.reserve(num_threads - 1);
    for (std::size_t i = 1; i < num_threads; ++i)
        p->threads.emplace_back(worker_main, p, (int)i);
    return p;
}

void pool_destroy(ThreadPool* p) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> lk(p->sleep_m);
        p->stop.store(true);
    }
    p->sleep_cv.notify_all();
    for (auto& t : p->threads) t.join();
    delete p;
}

std::size_t pool_size(const ThreadPool* p) { return p->n; }

int pool_worker_id() { return tls_id; }

void pool_invoke(ThreadPool* p, TaskFn fn, void* arg) {
    if (tls_pool == p) {
        fn(arg);
        return;
    }
    InvokeGuard guard(p);
    fn(arg);
}

void group_spawn(ThreadPool* p, TaskGroup* g, TaskFn fn, void* arg) {
    if (tls_pool != p) {  // not inside this pool: run inline
        fn(arg);
        return;
    }
    g->pending.fetch_add(1, std::memory_order_relaxed);
    push_task(p, tls_id, Task{fn, arg, g});
}

void group_wait(ThreadPool* p, TaskGroup* g) {
    if (tls_pool != p) return;  // tasks ran inline, nothing pending
    const int id = tls_id;
    unsigned idle = 0;
    while (g->pending.load(std::memory_order_acquire) != 0) {
        Task t;
        if (find_task(p, id, t)) {
            run_task(p, id, t);
            idle = 0;
        } else if (++idle > 32) {
            std::this_thread::yield();
        }
    }
}

// ---------------------------------------------------------------- parallel range

namespace {

struct RunCtx {
    ThreadPool* p;
    PoolFn fn;
    void* ctx;
    std::size_t grain;
};

struct RangeArg {
    const RunCtx* rc;
    std::size_t lo, hi;
};

void range_rec(const RunCtx& rc, std::size_t lo, std::size_t hi);

void range_task(void* a) {
    RangeArg* r = static_cast<RangeArg*>(a);
    range_rec(*r->rc, r->lo, r->hi);
}

void range_rec(const RunCtx& rc, std::size_t lo, std::size_t hi) {
    if (hi - lo <= rc.grain) {
        const std::size_t tid = (tls_pool == rc.p) ? (std::size_t)tls_id : 0;
        rc.fn(rc.ctx, tid, lo, hi);
        return;
    }
    const std::size_t mid = lo + (hi - lo) / 2;
    TaskGroup g;
    RangeArg right{&rc, mid, hi};
    group_spawn(rc.p, &g, range_task, &right);
    range_rec(rc, lo, mid);
    group_wait(rc.p, &g);
}

} // namespace

void pool_run(ThreadPool* p, PoolFn fn, void* ctx,
              std::size_t begin, std::size_t end, std::size_t grain) {
    if (begin >= end) return;
    const std::size_t n = end - begin;
    if (grain == 0) grain = std::max<std::size_t>(1, n / (p->n * 8));
    if (p->n == 1 || n <= grain) {
        fn(ctx, 0, begin, end);
        return;
    }
    RunCtx rc{p, fn, ctx, grain};
    RangeArg root{&rc, begin, end};
    pool_invoke(p, range_task, &root);
}

PoolStats pool_stats(const ThreadPool* p) {
    PoolStats s{0, 0};
    for (const auto& w : p->slots) {
        s.executed += w->executed.load(std::memory_order_relaxed);
        s.steals += w->steals.load(std::memory_order_relaxed);
    }
    return s;
}

void pool_stats_reset(ThreadPool* p) {
    for (auto& w : p->slots) {
        w->executed.store(0, std::memory_order_relaxed);
        w->steals.store(0, std::memory_order_relaxed);
    }
}

} // namespace parlib