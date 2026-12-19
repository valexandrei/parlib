#include "parlib/bfs.h"

#include <random>

#ifdef _OPENMP
#include <omp.h>
#endif

Graph graph_random(int n, std::size_t m, unsigned seed) {
    Graph g;
    g.n = n;
    g.offsets.assign((std::size_t)n + 1, 0);
    std::mt19937_64 rng(seed);

    std::vector<int> eu(m), ev(m);
    for (std::size_t i = 0; i < m; ++i) {
        const int u = (int)(rng() % (unsigned long long)n);
        const int v = (int)(rng() % (unsigned long long)n);
        eu[i] = u;
        ev[i] = v;
        g.offsets[(std::size_t)u + 1]++;
        g.offsets[(std::size_t)v + 1]++;
    }
    for (int v = 0; v < n; ++v) g.offsets[(std::size_t)v + 1] += g.offsets[(std::size_t)v];

    g.adj.resize(2 * m);
    std::vector<std::size_t> pos(g.offsets.begin(), g.offsets.end() - 1);
    for (std::size_t i = 0; i < m; ++i) {
        g.adj[pos[(std::size_t)eu[i]]++] = ev[i];
        g.adj[pos[(std::size_t)ev[i]]++] = eu[i];
    }
    return g;
}

void bfs_seq(const Graph& g, int src, int* dist) {
    const int n = g.n;
    for (int v = 0; v < n; ++v) dist[v] = -1;
    if (n == 0) return;

    std::vector<int> queue((std::size_t)n);
    std::size_t head = 0, tail = 0;
    dist[src] = 0;
    queue[tail++] = src;
    while (head < tail) {
        const int u = queue[head++];
        for (std::size_t e = g.offsets[(std::size_t)u]; e < g.offsets[(std::size_t)u + 1]; ++e) {
            const int v = g.adj[e];
            if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                queue[tail++] = v;
            }
        }
    }
}

void bfs_omp(const Graph& g, int src, int* dist, int threads) {
#ifndef _OPENMP
    (void)threads;
    bfs_seq(g, src, dist);
#else
    const int n = g.n;
    if (threads < 1) threads = 1;
    for (int v = 0; v < n; ++v) dist[v] = -1;
    if (n == 0) return;

    // visited[v] = 1 cand cineva a "revendicat" nodul v (atomic capture = test-and-set).
    std::vector<int> visited((std::size_t)n, 0);
    std::vector<int> frontier, next;
    std::vector<std::vector<int> > local((std::size_t)threads);
    frontier.push_back(src);
    visited[(std::size_t)src] = 1;
    dist[src] = 0;
    int level = 0;

    #pragma omp parallel num_threads(threads)
    {
        std::vector<int>& mine = local[(std::size_t)omp_get_thread_num()];
        while (true) {
            mine.clear();
            const long long fsize = (long long)frontier.size();

            #pragma omp for schedule(dynamic, 64)
            for (long long i = 0; i < fsize; ++i) {
                const int u = frontier[(std::size_t)i];
                for (std::size_t e = g.offsets[(std::size_t)u]; e < g.offsets[(std::size_t)u + 1]; ++e) {
                    const int v = g.adj[e];
                    int seen;
                    #pragma omp atomic read
                    seen = visited[(std::size_t)v];
                    if (seen) continue;  // verificare ieftina inainte de operatia atomica
                    int old;
                    #pragma omp atomic capture
                    { old = visited[(std::size_t)v]; visited[(std::size_t)v] = 1; }
                    if (old == 0) {  // doar castigatorul scrie dist si adauga nodul
                        dist[v] = level + 1;
                        mine.push_back(v);
                    }
                }
            }  // bariera implicita: toate thread-urile au terminat nivelul

            #pragma omp single
            {
                std::size_t total = 0;
                for (std::size_t t = 0; t < local.size(); ++t) total += local[t].size();
                next.clear();
                next.reserve(total);
                for (std::size_t t = 0; t < local.size(); ++t)
                    next.insert(next.end(), local[t].begin(), local[t].end());
                frontier.swap(next);
                ++level;
            }  // bariera implicita

            if (frontier.empty()) break;
        }
    }
#endif
}