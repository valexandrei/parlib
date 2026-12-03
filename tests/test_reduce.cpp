#include <cstdio>
#include <random>
#include <vector>
#include "parlib/reduce.h"

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                 \
        }                                                               \
    } while (0)

static void check_size(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<int> v(n);
    for (auto& x : v) x = (int)(rng() % 2001) - 1000;  // si valori negative
    long long expected = reduce_sum_seq(v.data(), n);
    for (int t : {1, 2, 3, 4, 8}) {
        CHECK(reduce_sum_omp(v.data(), n, t) == expected);
    }
    CHECK(reduce_sum_omp(v.data(), n, 0) == expected);
}

int main() {
    // cazuri limita
    check_size(0, 1);
    check_size(1, 2);
    check_size(2, 3);
    check_size(7, 4);   // mai putine elemente decat thread-uri
    // marimi mari / impare
    check_size(1000, 5);
    check_size(1000003, 6);

    // toate elementele egale (duplicate)
    std::vector<int> same(100000, 5);
    CHECK(reduce_sum_seq(same.data(), same.size()) == 500000LL);
    CHECK(reduce_sum_omp(same.data(), same.size(), 4) == 500000LL);

    if (failures == 0) std::printf("OK\n");
    return failures == 0 ? 0 : 1;
}
