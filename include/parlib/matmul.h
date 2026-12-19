#pragma once
#include <cstddef>

// Inmultire de matrici patrate n x n, row-major, double: C = A * B.
// C trebuie sa fie alocat de apelant (n*n elemente); continutul initial nu conteaza.

void matmul_naive_seq(const double* A, const double* B, double* C, std::size_t n);
void matmul_blocked_seq(const double* A, const double* B, double* C, std::size_t n);
void matmul_naive_omp(const double* A, const double* B, double* C, std::size_t n, int threads);
void matmul_blocked_omp(const double* A, const double* B, double* C, std::size_t n, int threads);