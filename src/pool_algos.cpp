#include "parlib/pool_algos.h"

#include "parlib/bfs.h"        // Graph
#include "parlib/msort.h"       // msort_seq(int* a, int* tmp, size_t n), used for the leaves
#include "parlib/parallel_for.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

namespace parlib {

// ---------------------------------------------------------------- scan

void scan_inclusive_pool(const int* a, long long* out, std::size_t n, ThreadPool* p) {
    if (n == 0) return;
    const std::size_t B = std::min(n, pool_size(p) * 4);   // blocks: a few per worker
    auto block_lo = [&](std::size_t b) { return n * b / B; };
    std::vector<long long> sums(B);

    // pass 1: sum of every block
    parallel_for(p, 0, B, 1, [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t lo = block_lo(b), hi = block_lo(b + 1);   // computed once, not per element
            long long s = 0;
            for (std::size_t i = lo; i < hi; ++i) s += a[i];
            sums[b] = s;
        }
    });

    // exclusive prefix over the block sums (B is tiny)
    long long run = 0;
    for (std::size_t b = 0; b < B; ++b) {
        const long long s = sums[b];
        sums[b] = run;
        run += s;
    }

    // pass 2: local scan of every block, starting from its offset
    parallel_for(p, 0, B, 1, [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            const std::size_t lo = block_lo(b), hi = block_lo(b + 1);   // computed once, not per element
            long long acc = sums[b];
            for (std::size_t i = lo; i < hi; ++i) {
                acc += a[i];
                out[i] = acc;
            }
        }
    });
}

// ---------------------------------------------------------------- merge sort

namespace {

constexpr std::size_t kLeaf = 1u << 13;        // below this: sequential merge sort
constexpr std::size_t kMergeCutoff = 1u << 13; // below this: sequential merge

struct MergeArg {
    ThreadPool* p;
    const int* x; std::size_t nx;
    const int* y; std::size_t ny;
    int* out;
};

void pmerge(ThreadPool* p, const int* x, std::size_t nx, const int* y, std::size_t ny, int* out);

void merge_task(void* a) {
    MergeArg* m = static_cast<MergeArg*>(a);
    pmerge(m->p, m->x, m->nx, m->y, m->ny, m->out);
}

// Merges the sorted runs x[0..nx) and y[0..ny) into out[0..nx+ny).
// Splits the larger run at its median, finds the matching position in the other by
// binary search, then merges the two halves independently (one of them as a task).
void pmerge(ThreadPool* p, const int* x, std::size_t nx, const int* y, std::size_t ny, int* out) {
    if (nx < ny) {
        std::swap(x, y);
        std::swap(nx, ny);
    }
    if (nx + ny <= kMergeCutoff) {
        std::merge(x, x + nx, y, y + ny, out);
        return;
    }
    const std::size_t mx = nx / 2;
    const int pivot = x[mx];
    const std::size_t my = (std::size_t)(std::lower_bound(y, y + ny, pivot) - y);
    out[mx + my] = pivot;

    TaskGroup g;
    MergeArg right{p, x + mx + 1, nx - mx - 1, y + my, ny - my, out + mx + my + 1};
    group_spawn(p, &g, merge_task, &right);
    pmerge(p, x, mx, y, my, out);
    group_wait(p, &g);
}

struct SortArg {
    ThreadPool* p;
    int* a;
    int* tmp;
    std::size_t n;
    bool to_tmp;  // true: result must end in tmp; false: in a
};

void sort_rec(ThreadPool* p, int* a, int* tmp, std::size_t n, bool to_tmp);

void sort_task(void* arg) {
    SortArg* s = static_cast<SortArg*>(arg);
    sort_rec(s->p, s->a, s->tmp, s->n, s->to_tmp);
}

// Ping-pong between a and tmp: the children are sorted into the buffer that is NOT the
// destination of this level, then merged into the destination. No extra copies except at leaves.
void sort_rec(ThreadPool* p, int* a, int* tmp, std::size_t n, bool to_tmp) {
    if (n <= kLeaf) {
        msort_seq(a, tmp, n);
        if (to_tmp) std::memcpy(tmp, a, n * sizeof(int));
        return;
    }
    const std::size_t h = n / 2;
    TaskGroup g;
    SortArg right{p, a + h, tmp + h, n - h, !to_tmp};
    group_spawn(p, &g, sort_task, &right);
    sort_rec(p, a, tmp, h, !to_tmp);
    group_wait(p, &g);
    if (to_tmp) pmerge(p, a, h, a + h, n - h, tmp);
    else        pmerge(p, tmp, h, tmp + h, n - h, a);
}

} // namespace

void msort_pool(int* a, int* tmp, std::size_t n, ThreadPool* p) {
    if (n == 0) return;
    SortArg root{p, a, tmp, n, false};
    pool_invoke(p, sort_task, &root);
}

// ---------------------------------------------------------------- matmul

void matmul_naive_pool(const double* A, const double* B, double* C, std::size_t n, ThreadPool* p) {
    parallel_for(p, 0, n, 0, [&](std::size_t i0, std::size_t i1) {
        for (std::size_t i = i0; i < i1; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
                C[i * n + j] = s;
            }
    });
}

void matmul_blocked_pool(const double* A, const double* B, double* C, std::size_t n, ThreadPool* p) {
    constexpr std::size_t BS = 64;     // tile size over k and j
    constexpr std::size_t ROWS = 16;   // rows per task
    parallel_for(p, 0, n, ROWS, [&](std::size_t i0, std::size_t i1) {
        std::fill(C + i0 * n, C + i1 * n, 0.0);
        for (std::size_t kk = 0; kk < n; kk += BS) {
            const std::size_t k1 = std::min(kk + BS, n);
            for (std::size_t jj = 0; jj < n; jj += BS) {
                const std::size_t j1 = std::min(jj + BS, n);
                for (std::size_t i = i0; i < i1; ++i) {
                    double* c = C + i * n;
                    for (std::size_t k = kk; k < k1; ++k) {
                        const double a = A[i * n + k];
                        const double* b = B + k * n;
                        for (std::size_t j = jj; j < j1; ++j) c[j] += a * b[j];
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------- bfs

void bfs_pool(const Graph& g, int src, int* dist, ThreadPool* p) {
    const int n = g.n;
    if (n <= 0) return;

    static_assert(sizeof(std::atomic<int>) == sizeof(int) && alignof(std::atomic<int>) == alignof(int) &&
                      std::atomic<int>::is_always_lock_free,
                  "atomic<int> must be layout compatible with int");
    std::atomic<int>* d = reinterpret_cast<std::atomic<int>*>(dist);

    parallel_for(p, 0, (std::size_t)n, 0, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) dist[i] = -1;
    });

    const std::size_t P = pool_size(p);
    struct alignas(64) Local { std::vector<int> v; };
    std::vector<Local> local(P);
    std::vector<std::size_t> off(P);

    std::vector<int> cur;
    cur.push_back(src);
    dist[src] = 0;

    for (int level = 0; !cur.empty(); ++level) {
        const int nd = level + 1;
        const std::size_t grain = std::max<std::size_t>(64, cur.size() / (P * 8));

        parallel_for_tid(p, 0, cur.size(), grain, [&](std::size_t tid, std::size_t lo, std::size_t hi) {
            std::vector<int>& out = local[tid].v;
            for (std::size_t k = lo; k < hi; ++k) {
                const int v = cur[k];
                for (std::size_t e = g.offsets[(std::size_t)v]; e < g.offsets[(std::size_t)v + 1]; ++e) {
                    const int u = g.adj[e];
                    if (d[u].load(std::memory_order_relaxed) != -1) continue;
                    int expected = -1;
                    if (d[u].compare_exchange_strong(expected, nd, std::memory_order_relaxed))
                        out.push_back(u);
                }
            }
        });

        // next frontier = concatenation of the per-worker vectors
        std::size_t total = 0;
        for (std::size_t t = 0; t < P; ++t) {
            off[t] = total;
            total += local[t].v.size();
        }
        cur.resize(total);
        auto copy_back = [&](std::size_t t0, std::size_t t1) {
            for (std::size_t t = t0; t < t1; ++t) {
                std::copy(local[t].v.begin(), local[t].v.end(), cur.begin() + (std::ptrdiff_t)off[t]);
                local[t].v.clear();
            }
        };
        if (total < 4096) copy_back(0, P);
        else parallel_for(p, 0, P, 1, copy_back);
    }
}

} // namespace parlib