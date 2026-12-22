#pragma once
// Work-stealing thread pool with nested fork-join, procedural interface
// (opaque struct + free functions).
//
// Model:
//  * A pool of size N has N workers: N-1 spawned threads plus the calling thread,
//    which becomes worker 0 for the duration of pool_invoke / pool_run.
//  * Each worker owns a deque. group_spawn pushes on the calling worker's deque;
//    idle workers steal from the front of other deques.
//  * group_wait helps: while waiting it executes other tasks instead of blocking,
//    so tasks can spawn and wait on sub-tasks to any depth (divide and conquer).
//  * Only ONE external thread may call pool_invoke / pool_run on a pool at a time.
//    Inside a task, nesting is fine (including nested pool_run).
//  * Tasks must not throw (an escaping exception terminates the program).
#include <atomic>
#include <cstddef>

namespace parlib {

struct ThreadPool;

using TaskFn = void (*)(void* arg);
// Range task: process the half-open range [lo, hi). tid is in [0, pool_size).
using PoolFn = void (*)(void* ctx, std::size_t tid, std::size_t lo, std::size_t hi);

// Counter of the tasks spawned into a group that have not finished yet.
// Must outlive its tasks: always call group_wait before it goes out of scope.
struct TaskGroup {
    std::atomic<std::size_t> pending{0};
};

// num_threads == 0 -> std::thread::hardware_concurrency() (or 1 if unknown).
ThreadPool* pool_create(std::size_t num_threads);
void        pool_destroy(ThreadPool* p);
std::size_t pool_size(const ThreadPool* p);

// Id of the calling worker in [0, pool_size), or -1 if the caller is not inside the pool.
int pool_worker_id();

// Runs fn(arg) with the calling thread acting as worker 0. Inside fn, group_spawn /
// group_wait / pool_run are available. If already inside this pool, just calls fn(arg).
void pool_invoke(ThreadPool* p, TaskFn fn, void* arg);

// Spawns fn(arg) as a task of group g (call from inside the pool).
// Outside the pool the task simply runs inline, so the code stays correct.
void group_spawn(ThreadPool* p, TaskGroup* g, TaskFn fn, void* arg);

// Waits until every task of g has finished, executing other tasks meanwhile.
void group_wait(ThreadPool* p, TaskGroup* g);

// Parallel loop over [begin, end): recursive halving down to chunks of `grain`
// elements, chunks balanced by work stealing. grain == 0 -> automatic
// (about 8 chunks per thread). Callable from outside the pool or from inside a task.
void pool_run(ThreadPool* p, PoolFn fn, void* ctx,
              std::size_t begin, std::size_t end, std::size_t grain);

// Scheduler counters (approximate while jobs are running).
struct PoolStats {
    std::size_t executed;   // tasks executed (all workers)
    std::size_t steals;     // tasks taken from another worker's deque
};
PoolStats pool_stats(const ThreadPool* p);
void      pool_stats_reset(ThreadPool* p);

} // namespace parlib