#pragma once
#include <cstddef>

// Prefix sum inclusiv: out[i] = in[0] + in[1] + ... + in[i].
// Intrarea e int, iesirea e long long, ca sumele partiale sa nu depaseasca int.
// `in` si `out` nu trebuie sa se suprapuna; `out` are loc pentru n elemente.
void scan_inclusive_seq(const int* in, long long* out, std::size_t n);

// Varianta OpenMP in doua treceri: suma pe blocuri, apoi scan local cu offset.
void scan_inclusive_omp(const int* in, long long* out, std::size_t n, int threads);
