#include "parlib/matmul.h"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

// Dimensiunea unui bloc (BS x BS doubles = 32 KB per bloc, ~3 blocuri incap in L2).
static const std::size_t BS = 64;

// Varianta naiva (i, j, k): B este parcursa pe coloane, deci nefriendly cu cache-ul.
static void naive_row(const double* A, const double* B, double* C, std::size_t n, std::size_t i) {
    for (std::size_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (std::size_t k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
        C[i * n + j] = s;
    }
}

void matmul_naive_seq(const double* A, const double* B, double* C, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) naive_row(A, B, C, n, i);
}

// Calculeaza un singur bloc C[ii..ii+BS)[jj..jj+BS). Fiecare bloc e scris de un singur thread,
// deci nu avem nevoie de sincronizare. Ordinea i-k-j face accesul la B si C secvential.
static void compute_tile(const double* A, const double* B, double* C, std::size_t n,
                         std::size_t ii, std::size_t jj) {
    const std::size_t iMax = std::min(ii + BS, n);
    const std::size_t jMax = std::min(jj + BS, n);
    for (std::size_t i = ii; i < iMax; ++i)
        for (std::size_t j = jj; j < jMax; ++j) C[i * n + j] = 0.0;

    for (std::size_t kk = 0; kk < n; kk += BS) {
        const std::size_t kMax = std::min(kk + BS, n);
        for (std::size_t i = ii; i < iMax; ++i) {
            for (std::size_t k = kk; k < kMax; ++k) {
                const double aik = A[i * n + k];
                for (std::size_t j = jj; j < jMax; ++j) C[i * n + j] += aik * B[k * n + j];
            }
        }
    }
}

void matmul_blocked_seq(const double* A, const double* B, double* C, std::size_t n) {
    for (std::size_t ii = 0; ii < n; ii += BS)
        for (std::size_t jj = 0; jj < n; jj += BS) compute_tile(A, B, C, n, ii, jj);
}

void matmul_naive_omp(const double* A, const double* B, double* C, std::size_t n, int threads) {
#ifndef _OPENMP
    (void)threads;
    matmul_naive_seq(A, B, C, n);
#else
    if (threads < 1) threads = 1;
    const long long N = (long long)n;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (long long i = 0; i < N; ++i) naive_row(A, B, C, n, (std::size_t)i);
#endif
}

void matmul_blocked_omp(const double* A, const double* B, double* C, std::size_t n, int threads) {
#ifndef _OPENMP
    (void)threads;
    matmul_blocked_seq(A, B, C, n);
#else
    if (threads < 1) threads = 1;
    const long long nb = (long long)((n + BS - 1) / BS);
    const long long tiles = nb * nb;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (long long t = 0; t < tiles; ++t) {
        const std::size_t ii = (std::size_t)(t / nb) * BS;
        const std::size_t jj = (std::size_t)(t % nb) * BS;
        compute_tile(A, B, C, n, ii, jj);
    }
#endif
}