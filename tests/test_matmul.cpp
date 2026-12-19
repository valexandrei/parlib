#include "parlib/matmul.h"

#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(7);
    const std::size_t sizes[] = {1, 2, 3, 63, 64, 65, 130, 257};
    const int threads[] = {1, 2, 3, 4, 12};
    bool ok = true;

    for (std::size_t n : sizes) {
        // Valori intregi mici: toate sumele sunt exacte in double, deci comparam cu ==.
        std::vector<double> A(n * n), B(n * n), ref(n * n), C(n * n);
        for (auto& x : A) x = (double)(rng() % 4);
        for (auto& x : B) x = (double)(rng() % 4);
        matmul_naive_seq(A.data(), B.data(), ref.data(), n);

        matmul_blocked_seq(A.data(), B.data(), C.data(), n);
        if (C != ref) { std::printf("FAIL blocked_seq n=%zu\n", n); ok = false; }

        for (int t : threads) {
            std::fill(C.begin(), C.end(), -1.0);
            matmul_naive_omp(A.data(), B.data(), C.data(), n, t);
            if (C != ref) { std::printf("FAIL naive_omp n=%zu t=%d\n", n, t); ok = false; }

            std::fill(C.begin(), C.end(), -1.0);
            matmul_blocked_omp(A.data(), B.data(), C.data(), n, t);
            if (C != ref) { std::printf("FAIL blocked_omp n=%zu t=%d\n", n, t); ok = false; }
        }
    }
    std::puts(ok ? "test_matmul: OK" : "test_matmul: FAILED");
    return ok ? 0 : 1;
}