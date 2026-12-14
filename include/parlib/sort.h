#pragma once
#include <cstddef>

// Merge sort pe int, crescator, in-place la nivelul interfetei: `a` e sortat pe loc.
// `tmp` e un buffer auxiliar de n elemente, alocat de apelant (nu se aloca nimic intern,
// ca benchmark-ul sa masoare doar sortarea). `a` si `tmp` nu trebuie sa se suprapuna.

// Varianta secventiala.
void sort_merge_seq(int* a, int* tmp, std::size_t n);

// Varianta OpenMP: apeluri recursive ca task-uri, cu cutoff pe dimensiune
// (sub cutoff se sorteaza secvential). Merge-ul final ramane secvential.
void sort_merge_omp(int* a, int* tmp, std::size_t n, int threads);
