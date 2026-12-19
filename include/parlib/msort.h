#pragma once
#include <cstddef>

// Sorteaza a[0..n) crescator. tmp = buffer auxiliar de n elemente (alocat de apelant).

// Merge sort secvential (ping-pong, insertion sort pe bucati mici).
void msort_seq(int* a, int* tmp, std::size_t n);

// Merge sort cu task-uri OpenMP; merge-ul final ramane secvential.
void msort_omp(int* a, int* tmp, std::size_t n, int threads);

// Merge sort cu task-uri OpenMP si merge paralel (binary search split).
void msort_omp_pm(int* a, int* tmp, std::size_t n, int threads);