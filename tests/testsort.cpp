// Teste de corectitudine pentru sort_merge_seq / sort_merge_omp, comparate cu std::sort (fara framework).
#include <algorithm>
#include <climits>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "parlib/sort.h"

static int failures = 0;

#define CHECK(cond, ...)                                                \
    do {                                                                \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            std::fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static void check_sort(const std::vector<int>& input, const std::string& what) {
    std::vector<int> ref = input;
    std::sort(ref.begin(), ref.end());
    const std::size_t n = input.size();

    {
        std::vector<int> v = input, tmp(n ? n : 1);
        sort_merge_seq(v.data(), tmp.data(), n);
        CHECK(v == ref, "seq: %s (n=%zu)", what.c_str(), n);
    }
    for (int t = 1; t <= 13; ++t) {
        std::vector<int> v = input, tmp(n ? n : 1);
        sort_merge_omp(v.data(), tmp.data(), n, t);
        CHECK(v == ref, "omp: %s (n=%zu, t=%d)", what.c_str(), n, t);
    }
}

int main() {
    // cazuri limita
    check_sort({}, "n=0");
    check_sort({7}, "n=1");
    check_sort({2, 1}, "n=2 inversat");
    check_sort({1, 2}, "n=2 sortat");
    check_sort({3, 1, 2}, "n=3");
    check_sort({5, 5, 5, 5, 5, 5, 5}, "toate egale");
    check_sort({INT_MAX, INT_MIN, 0, -1, 1, INT_MIN, INT_MAX}, "extreme");

    std::mt19937_64 rng(2024);

    // dimensiuni in jurul pragurilor (insertion sort 32, task-uri 4096) si dimensiuni care nu se impart exact
    for (std::size_t n : {31u, 32u, 33u, 63u, 64u, 65u, 100u, 1000u, 4095u, 4096u, 4097u, 20011u, 100003u}) {
        std::vector<int> v(n);
        for (auto& x : v) x = (int)rng();
        check_sort(v, "random n=" + std::to_string(n));
    }

    // tipare diferite pe dimensiuni mari: unde se creeaza efectiv task-uri
    for (std::size_t n : {100000u, 1000003u}) {
        std::vector<int> v(n);

        for (auto& x : v) x = (int)rng();
        check_sort(v, "random");

        for (std::size_t i = 0; i < n; ++i) v[i] = (int)i;
        check_sort(v, "sortat");

        for (std::size_t i = 0; i < n; ++i) v[i] = (int)(n - i);
        check_sort(v, "invers sortat");

        std::fill(v.begin(), v.end(), 42);
        check_sort(v, "toate egale");

        for (auto& x : v) x = (int)(rng() % 5);
        check_sort(v, "putine valori distincte");

        for (std::size_t i = 0; i < n; ++i) v[i] = (int)(i % 1000);
        check_sort(v, "dinti de fierastrau");

        for (auto& x : v) x = (rng() & 1) ? INT_MAX : INT_MIN;
        check_sort(v, "doar extreme");
    }

    if (failures == 0) { std::puts("OK"); return 0; }
    std::fprintf(stderr, "%d verificari esuate\n", failures);
    return 1;
}
