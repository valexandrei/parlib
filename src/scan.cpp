#include "parlib/scan.h"

#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

void scan_inclusive_seq(const int* in, long long* out, std::size_t n) {
    long long running = 0;
    for (std::size_t i = 0; i < n; ++i) {
        running += in[i];
        out[i] = running;
    }
}

void scan_inclusive_omp(const int* in, long long* out, std::size_t n, int threads) {
#ifndef _OPENMP
    (void)threads;
    scan_inclusive_seq(in, out, n);
#else
    if (n == 0) return;
    if (threads < 1) threads = 1;

    // Cate o suma partiala pe thread, la 64 de bytes distanta (8 x long long),
    // ca thread-urile sa nu scrie in aceeasi linie de cache (false sharing).
    const std::size_t PAD = 8;
    std::vector<long long> sums((std::size_t)threads * PAD, 0);

    #pragma omp parallel num_threads(threads)
    {
        const std::size_t t = (std::size_t)omp_get_thread_num();
        const std::size_t nt = (std::size_t)omp_get_num_threads();  // poate fi < threads
        const std::size_t lo = n * t / nt;
        const std::size_t hi = n * (t + 1) / nt;

        // Trecerea 1: suma blocului meu.
        long long s = 0;
        for (std::size_t i = lo; i < hi; ++i) s += in[i];
        sums[t * PAD] = s;

        #pragma omp barrier

        // Offset = suma blocurilor de dinaintea mea (nt e mic, costul e neglijabil).
        long long running = 0;
        for (std::size_t j = 0; j < t; ++j) running += sums[j * PAD];

        // Trecerea 2: scan local, pornind de la offset.
        for (std::size_t i = lo; i < hi; ++i) {
            running += in[i];
            out[i] = running;
        }
    }
#endif
}
