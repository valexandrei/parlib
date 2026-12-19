#include "parlib/msort.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

// Ruleaza toate cele 3 variante pe aceleasi date si compara cu std::sort.
static bool check(const std::vector<int>& input, const char* what) {
    const std::size_t n = input.size();
    std::vector<int> ref = input;
    std::sort(ref.begin(), ref.end());

    std::vector<int> a(n), tmp(n);
    bool ok = true;

    a = input;
    msort_seq(a.data(), tmp.data(), n);
    if (a != ref) { std::printf("FAIL msort_seq: %s n=%zu\n", what, n); ok = false; }

    const int threads[] = {1, 2, 3, 4, 7, 12};
    for (int t : threads) {
        a = input;
        msort_omp(a.data(), tmp.data(), n, t);
        if (a != ref) { std::printf("FAIL msort_omp: %s n=%zu t=%d\n", what, n, t); ok = false; }

        a = input;
        msort_omp_pm(a.data(), tmp.data(), n, t);
        if (a != ref) { std::printf("FAIL msort_omp_pm: %s n=%zu t=%d\n", what, n, t); ok = false; }
    }
    return ok;
}

int main() {
    std::mt19937 rng(42);
    // Dimensiuni alese in jurul cutoff-urilor (32, 4096, 8192, 16384) si dimensiuni "ciudate".
    const std::size_t sizes[] = {0, 1, 2, 3, 31, 32, 33, 1000, 4095, 4097,
                                 8193, 16383, 16385, 100003, 1000000};
    bool ok = true;

    for (std::size_t n : sizes) {
        std::vector<int> v(n);

        for (auto& x : v) x = (int)rng();
        ok &= check(v, "random");

        for (auto& x : v) x = (int)(rng() % 10);
        ok &= check(v, "many duplicates");

        std::fill(v.begin(), v.end(), 5);
        ok &= check(v, "all equal");

        std::iota(v.begin(), v.end(), 0);
        ok &= check(v, "sorted");

        std::reverse(v.begin(), v.end());
        ok &= check(v, "reversed");

        // aproape sortat: sortat, cu ~1% elemente interschimbate
        std::iota(v.begin(), v.end(), 0);
        for (std::size_t i = 0; n > 1 && i < n / 100 + 1; ++i)
            std::swap(v[rng() % n], v[rng() % n]);
        ok &= check(v, "nearly sorted");

        // valori extreme (overflow in comparatii ar aparea aici)
        for (auto& x : v) x = (rng() & 1) ? INT_MAX : INT_MIN;
        ok &= check(v, "int min/max");
    }

    std::puts(ok ? "test_msort: OK" : "test_msort: FAILED");
    return ok ? 0 : 1;
}