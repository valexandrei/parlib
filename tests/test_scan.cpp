// Teste de corectitudine pentru scan_inclusive_seq / scan_inclusive_omp (fara framework).
#include <climits>
#include <cstdio>
#include <random>
#include <vector>

#include "parlib/scan.h"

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

// Referinta scrisa independent de biblioteca.
static std::vector<long long> reference(const std::vector<int>& a) {
    std::vector<long long> r(a.size());
    long long s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { s += a[i]; r[i] = s; }
    return r;
}

static void check_all(const std::vector<int>& a, const char* what) {
    const std::vector<long long> ref = reference(a);
    const std::size_t n = a.size();

    std::vector<long long> out(n ? n : 1, -1);
    scan_inclusive_seq(a.data(), out.data(), n);
    for (std::size_t i = 0; i < n; ++i)
        if (out[i] != ref[i]) { CHECK(false, "seq %s: i=%zu", what, i); break; }

    for (int t = 1; t <= 13; ++t) {
        std::vector<long long> o(n ? n : 1, -1);
        scan_inclusive_omp(a.data(), o.data(), n, t);
        for (std::size_t i = 0; i < n; ++i)
            if (o[i] != ref[i]) {
                CHECK(false, "omp %s: t=%d i=%zu (got %lld, want %lld)", what, t, i, o[i], ref[i]);
                break;
            }
    }
}

int main() {
    // cazuri limita
    check_all({}, "n=0");
    check_all({5}, "n=1");
    check_all({3, -7}, "n=2");
    check_all({1, 2, 3}, "n < thread-uri");
    check_all({4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}, "duplicate");
    check_all({-1, -2, -3, -4, -5, -6, -7, -8, -9, -10}, "negative");

    // dimensiuni care nu se impart exact la numarul de thread-uri
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> d(-1000, 1000);
    for (std::size_t n : {7u, 8u, 9u, 100u, 1023u, 1024u, 1025u, 99991u, 1000003u}) {
        std::vector<int> a(n);
        for (auto& x : a) x = d(rng);
        char name[48];
        std::snprintf(name, sizeof name, "random n=%zu", n);
        check_all(a, name);
    }

    // sumele partiale nu trebuie sa dea overflow pe int: 100000 x INT_MAX ~ 2e14
    {
        std::vector<int> a(100000, INT_MAX);
        check_all(a, "INT_MAX (fara overflow)");
        std::vector<long long> o(a.size());
        scan_inclusive_omp(a.data(), o.data(), a.size(), 4);
        CHECK(o.back() == 100000LL * INT_MAX, "ultimul element: %lld", o.back());
    }

    if (failures == 0) { std::puts("OK"); return 0; }
    std::fprintf(stderr, "%d verificari esuate\n", failures);
    return 1;
}