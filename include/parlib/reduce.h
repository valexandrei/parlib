#pragma once
#include <cstddef>

// Suma elementelor. Rezultat pe 64 de biti ca sa evitam overflow la n mare.
long long reduce_sum_seq(const int* a, std::size_t n);

// Varianta OpenMP. threads <= 0 => numarul implicit de thread-uri.
long long reduce_sum_omp(const int* a, std::size_t n, int threads);
