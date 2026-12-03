#include "parlib/reduce.h"

long long reduce_sum_seq(const int* a, std::size_t n) {
    long long s = 0;
    for (std::size_t i = 0; i < n; i++) s += a[i];
    return s;
}

long long reduce_sum_omp(const int* a, std::size_t n, int threads) {
    long long s = 0;
    const long long N = (long long)n;
    if (threads > 0) {
        #pragma omp parallel for reduction(+ : s) num_threads(threads)
        for (long long i = 0; i < N; i++) s += a[i];
    } else {
        #pragma omp parallel for reduction(+ : s)
        for (long long i = 0; i < N; i++) s += a[i];
    }
    return s;
}
