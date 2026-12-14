#include "parlib/sort.h"

#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

// Sub aceasta dimensiune folosim insertion sort (mai rapid decat recursia pe bucati mici).
static const std::size_t INSERTION_MAX = 32;
// Cutoff minim pentru crearea de task-uri OpenMP: sub el, overhead-ul unui task nu se justifica.
static const std::size_t MIN_TASK_SIZE = 4096;

static void insertion_sort(int* a, std::size_t n) {
    for (std::size_t i = 1; i < n; ++i) {
        const int x = a[i];
        std::size_t j = i;
        while (j > 0 && a[j - 1] > x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

// Interclaseaza doua siruri sortate (a: na elemente, b: nb elemente) in out. Stabil.
static void merge_runs(const int* a, std::size_t na, const int* b, std::size_t nb, int* out) {
    std::size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) out[k++] = (b[j] < a[i]) ? b[j++] : a[i++];
    while (i < na) out[k++] = a[i++];
    while (j < nb) out[k++] = b[j++];
}

// Merge sort cu doua buffere care isi schimba rolurile (ping-pong), fara copiere inapoi la fiecare nivel.
// Preconditie: dst[0..n) si src[0..n) contin aceleasi date. Rezultatul sortat ramane in dst.
static void msort_pp(int* dst, int* src, std::size_t n) {
    if (n <= INSERTION_MAX) {
        insertion_sort(dst, n);
        return;
    }
    const std::size_t mid = n / 2;
    msort_pp(src, dst, mid);                    // jumatatea stanga, sortata in src
    msort_pp(src + mid, dst + mid, n - mid);    // jumatatea dreapta, sortata in src
    merge_runs(src, mid, src + mid, n - mid, dst);
}

void sort_merge_seq(int* a, int* tmp, std::size_t n) {
    if (n < 2) return;
    std::memcpy(tmp, a, n * sizeof(int));
    msort_pp(a, tmp, n);
}

#ifdef _OPENMP
static void msort_pp_par(int* dst, int* src, std::size_t n, std::size_t cutoff) {
    if (n <= cutoff) {
        msort_pp(dst, src, n);
        return;
    }
    const std::size_t mid = n / 2;
    #pragma omp task firstprivate(dst, src, mid, cutoff)
    msort_pp_par(src, dst, mid, cutoff);
    msort_pp_par(src + mid, dst + mid, n - mid, cutoff);
    #pragma omp taskwait
    merge_runs(src, mid, src + mid, n - mid, dst);
}
#endif

void sort_merge_omp(int* a, int* tmp, std::size_t n, int threads) {
#ifndef _OPENMP
    (void)threads;
    sort_merge_seq(a, tmp, n);
#else
    if (n < 2) return;
    if (threads < 1) threads = 1;

    // Cu un singur thread nu cream task-uri (cutoff = n): masuram doar overhead-ul regiunii paralele.
    std::size_t cutoff = n;
    if (threads > 1) {
        cutoff = n / ((std::size_t)threads * 8);
        if (cutoff < MIN_TASK_SIZE) cutoff = MIN_TASK_SIZE;
    }

    const long long N = (long long)n;
    #pragma omp parallel num_threads(threads)
    {
        // copiem datele in tmp in paralel (preconditia pentru msort_pp: ambele buffere au aceleasi date)
        #pragma omp for schedule(static)
        for (long long i = 0; i < N; ++i) tmp[i] = a[i];

        #pragma omp single
        msort_pp_par(a, tmp, n, cutoff);
    }
#endif
}
