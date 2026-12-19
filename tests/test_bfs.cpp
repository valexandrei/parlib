#include "parlib/bfs.h"

#include <cstdio>
#include <vector>

int main() {
    bool ok = true;

    // Graf lant 0-1-2-3-4 + nod izolat 5
    {
        Graph g;
        g.n = 6;
        g.offsets = {0, 1, 3, 5, 7, 8, 8};
        g.adj = {1, 0, 2, 1, 3, 2, 4, 3};
        const int expect[6] = {0, 1, 2, 3, 4, -1};
        for (int t : {1, 2, 4}) {
            std::vector<int> d(6);
            bfs_omp(g, 0, d.data(), t);
            for (int i = 0; i < 6; ++i)
                if (d[i] != expect[i]) { std::printf("FAIL chain t=%d v=%d\n", t, i); ok = false; }
        }
    }

    // Grafuri aleatoare: distantele BFS sunt unice, deci seq si omp trebuie sa coincida exact.
    const int ns[] = {1, 10, 1000, 200000};
    const double ratios[] = {0.5, 1.0, 5.0};
    for (int n : ns) {
        for (double r : ratios) {
            Graph g = graph_random(n, (std::size_t)(n * r), 123);
            std::vector<int> ref((std::size_t)n), d((std::size_t)n);
            bfs_seq(g, 0, ref.data());
            for (int t : {1, 2, 3, 4, 12}) {
                bfs_omp(g, 0, d.data(), t);
                if (d != ref) { std::printf("FAIL random n=%d r=%.1f t=%d\n", n, r, t); ok = false; }
            }
        }
    }
    std::puts(ok ? "test_bfs: OK" : "test_bfs: FAILED");
    return ok ? 0 : 1;
}