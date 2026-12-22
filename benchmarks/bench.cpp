// Benchmark parlib (nivel 2+): strong/weak scaling, speedup, eficienta, latime de banda,
// verificare de corectitudine, metadate despre masina. Cronometrarea ramane 100% in C++.
//
// Exemplu:
//   ./bench --algo reduce --sizes 1e6,1e7,1e8 --threads auto --runs 10 --out results/reduce.csv
//           --physical-cores 4 --cpu "Intel i7-xxxx"
//
// Interpretarea lui --sizes difera putin pentru algoritmii noi:
//   matmul*  : n = numarul de elemente al unei matrici (N*N); dimensiunea matricii e N = sqrt(n).
//              ex. 1e6 -> 1000x1000, 4e6 -> 2000x2000. Metrica: GFLOP/s (2*N^3 / timp).
//              Weak scaling nu e potrivit (munca creste ca N^3, nu liniar cu n): foloseste strong.
//   bfs      : n = numarul de noduri; graf aleator cu 4*n muchii neorientate (grad mediu 8).
//              Metrica: MTEPS (milioane de adiacente parcurse / secunda).
//
// Variantele "pool" ruleaza pe thread pool-ul propriu cu work stealing (src/thread_pool.cpp);
// variantele "omp" ruleaza pe OpenMP. Aceleasi date, acelasi baseline secvential, deci CSV-urile
// sunt direct comparabile.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "bench_common.h"
#include "parlib/bfs.h"
#include "parlib/matmul.h"
#include "parlib/msort.h"
#include "parlib/reduce.h"
#include "parlib/scan.h"
#include "parlib/sort.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------- registru de algoritmi
// Fiecare algoritm: o varianta secventiala si una paralela. Ambele intorc un checksum int64.
// Pentru un algoritm nou adaugi doua adaptoare si o linie in registry().
struct Algo {
    const char *name;
    const char *variant;  // "omp", "pool", ...
    int64_t (*seq)(const int *, size_t);
    int64_t (*par)(const int *, size_t, int);
    int bytes_per_elem;  // trafic util de memorie pe element, folosit pentru GB/s (0 = nu se aplica)
    // Optional: metrica proprie (GFLOP/s, MTEPS). work(n) = unitati de munca pe o rulare;
    // rata = work / timp / rate_div. Daca work == nullptr, coloanele rate/rate_unit raman goale.
    const char *rate_unit = nullptr;
    double rate_div = 1.0;
    double (*work)(size_t) = nullptr;
};

static int64_t reduce_seq_adapter(const int *a, size_t n) { return (int64_t)reduce_sum_seq(a, n); }
static int64_t reduce_omp_adapter(const int *a, size_t n, int t) { return (int64_t)reduce_sum_omp(a, n, t); }

// --- scan: iesirea e long long, deci avem nevoie de un buffer. Il refolosim intre apeluri,
// ca alocarea sa se intample la prima folosire (verificare / warm-up), nu in zona masurata.
static std::vector<long long> &scan_buf(size_t n) {
    static std::vector<long long> buf;
    if (buf.size() < n) buf.resize(n);
    return buf;
}

// Checksum O(1): ultimul element + 64 de pozitii egal distantate. Nu parcurge tot vectorul,
// ca sa nu adauge timp masurat. Corectitudinea completa e verificata in tests/test_scan.cpp.
static int64_t scan_checksum(const long long *out, size_t n) {
    if (n == 0) return 0;
    const size_t K = 64;
    uint64_t h = (uint64_t)out[n - 1];
    for (size_t k = 0; k < K; ++k) h = h * 1000003ULL + (uint64_t)out[n * k / K];
    return (int64_t)h;
}

static int64_t scan_seq_adapter(const int *a, size_t n) {
    std::vector<long long> &o = scan_buf(n);
    scan_inclusive_seq(a, o.data(), n);
    return scan_checksum(o.data(), n);
}
static int64_t scan_omp_adapter(const int *a, size_t n, int t) {
    std::vector<long long> &o = scan_buf(n);
    scan_inclusive_omp(a, o.data(), n, t);
    return scan_checksum(o.data(), n);
}

// --- sort: sorteaza o COPIE a datelor (intrarea e const si se reutilizeaza). Copierea intra in timpul
// masurat, la fel pentru toate variantele. Bufferele (copia si auxiliarul merge sort-ului) sunt
// refolosite intre apeluri, deci alocarea se intampla in verificare / warm-up, nu in zona masurata.
struct SortBufs {
    std::vector<int> work, tmp;
};
static SortBufs &sort_bufs(size_t n) {
    static SortBufs b;
    if (b.work.size() < n) {
        b.work.resize(n);
        b.tmp.resize(n);
    }
    return b;
}

// Checksum O(1): primul, ultimul element si 64 de pozitii egal distantate din vectorul sortat.
// Doua sortari corecte ale aceleiasi intrari dau acelasi vector, deci acelasi checksum.
// Corectitudinea completa e verificata in tests/test_sort.cpp si tests/test_msort.cpp.
static int64_t sort_checksum(const int *v, size_t n) {
    if (n == 0) return 0;
    const size_t K = 64;
    uint64_t h = (uint64_t)(uint32_t)v[0] * 31ULL + (uint64_t)(uint32_t)v[n - 1];
    for (size_t k = 0; k < K; ++k) h = h * 1000003ULL + (uint64_t)(uint32_t)v[n * k / K];
    return (int64_t)h;
}

static int64_t sort_seq_adapter(const int *a, size_t n) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    sort_merge_seq(b.work.data(), b.tmp.data(), n);
    return sort_checksum(b.work.data(), n);
}
static int64_t sort_omp_adapter(const int *a, size_t n, int t) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    sort_merge_omp(b.work.data(), b.tmp.data(), n, t);
    return sort_checksum(b.work.data(), n);
}
// std::sort ca baseline secvential (pentru algoritmii "sort_vs_std", "msort_pm_vs_std", "msort_pool_vs_std")
static int64_t std_sort_adapter(const int *a, size_t n) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    std::sort(b.work.begin(), b.work.begin() + (std::ptrdiff_t)n);
    return sort_checksum(b.work.data(), n);
}

// --- msort (src/msort.cpp): merge sort cu ping-pong; msort_omp = merge final secvential,
// msort_omp_pm = merge paralel. Acelasi tipar ca la sort (copie a datelor, buffere refolosite).
static int64_t msort_seq_adapter(const int *a, size_t n) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    msort_seq(b.work.data(), b.tmp.data(), n);
    return sort_checksum(b.work.data(), n);
}
static int64_t msort_omp_adapter(const int *a, size_t n, int t) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    msort_omp(b.work.data(), b.tmp.data(), n, t);
    return sort_checksum(b.work.data(), n);
}
static int64_t msort_pm_adapter(const int *a, size_t n, int t) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    msort_omp_pm(b.work.data(), b.tmp.data(), n, t);
    return sort_checksum(b.work.data(), n);
}

// --- matmul: n (din harness) = N*N elemente; matricile A, B (double, valori intregi 0..3) se genereaza
// deterministic in interior, independent de datele harness-ului, si se refolosesc intre apeluri.
// Valorile sunt intregi mici, deci sumele sunt exacte in double: naive si blocked dau acelasi rezultat.
struct MatBufs {
    size_t N = 0;
    std::vector<double> A, B, C;
};
static size_t mat_dim(size_t n) {
    size_t N = (size_t)std::sqrt((double)n);
    return N < 1 ? 1 : N;
}
static MatBufs &mat_bufs(size_t n) {
    static MatBufs m;
    const size_t N = mat_dim(n);
    if (m.N != N) {
        m.N = N;
        m.A.assign(N * N, 0.0);
        m.B.assign(N * N, 0.0);
        m.C.assign(N * N, 0.0);
        uint64_t s = 88172645463325252ULL;  // xorshift64
        auto next = [&s]() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            return s;
        };
        for (size_t i = 0; i < N * N; ++i) m.A[i] = (double)((next() >> 33) % 4);
        for (size_t i = 0; i < N * N; ++i) m.B[i] = (double)((next() >> 33) % 4);
    }
    return m;
}
// Checksum O(1): 64 de pozitii egal distantate din C (valorile sunt intregi exacte).
static int64_t mat_checksum(const double *C, size_t N) {
    const size_t tot = N * N;
    const size_t K = 64;
    uint64_t h = (uint64_t)C[tot - 1];
    for (size_t k = 0; k < K; ++k) h = h * 1000003ULL + (uint64_t)C[tot * k / K];
    return (int64_t)h;
}
static double matmul_work(size_t n) {
    const double N = (double)mat_dim(n);
    return 2.0 * N * N * N;  // N^3 inmultiri + N^3 adunari
}

static int64_t matmul_naive_seq_adapter(const int *, size_t n) {
    MatBufs &m = mat_bufs(n);
    matmul_naive_seq(m.A.data(), m.B.data(), m.C.data(), m.N);
    return mat_checksum(m.C.data(), m.N);
}
static int64_t matmul_naive_omp_adapter(const int *, size_t n, int t) {
    MatBufs &m = mat_bufs(n);
    matmul_naive_omp(m.A.data(), m.B.data(), m.C.data(), m.N, t);
    return mat_checksum(m.C.data(), m.N);
}
static int64_t matmul_blocked_seq_adapter(const int *, size_t n) {
    MatBufs &m = mat_bufs(n);
    matmul_blocked_seq(m.A.data(), m.B.data(), m.C.data(), m.N);
    return mat_checksum(m.C.data(), m.N);
}
static int64_t matmul_blocked_omp_adapter(const int *, size_t n, int t) {
    MatBufs &m = mat_bufs(n);
    matmul_blocked_omp(m.A.data(), m.B.data(), m.C.data(), m.N, t);
    return mat_checksum(m.C.data(), m.N);
}

// --- bfs: n (din harness) = numar de noduri; graf aleator cu 4*n muchii neorientate, construit o
// singura data per dimensiune (in verificare / warm-up). Sursa = nodul 0. Distantele BFS sunt unice,
// deci seq si omp trebuie sa dea acelasi checksum.
static const size_t BFS_EDGES_PER_VERTEX = 4;
struct BfsBufs {
    size_t n = 0;
    Graph g;
    std::vector<int> dist;
};
static BfsBufs &bfs_bufs(size_t n) {
    static BfsBufs b;
    if (b.n != n) {
        b.g = graph_random((int)n, n * BFS_EDGES_PER_VERTEX, 777);
        b.dist.assign(n, 0);
        b.n = n;
    }
    return b;
}
// Checksum O(1): 64 de pozitii egal distantate + ultimul nod (dist = -1 pentru noduri inaccesibile).
static int64_t bfs_checksum(const int *d, size_t n) {
    const size_t K = 64;
    uint64_t h = (uint64_t)(uint32_t)d[n - 1];
    for (size_t k = 0; k < K; ++k) h = h * 1000003ULL + (uint64_t)(uint32_t)d[n * k / K];
    return (int64_t)h;
}
static double bfs_work(size_t n) { return 2.0 * (double)n * (double)BFS_EDGES_PER_VERTEX; }  // intrari in adj

static int64_t bfs_seq_adapter(const int *, size_t n) {
    if (n == 0) return 0;
    BfsBufs &b = bfs_bufs(n);
    bfs_seq(b.g, 0, b.dist.data());
    return bfs_checksum(b.dist.data(), n);
}
static int64_t bfs_omp_adapter(const int *, size_t n, int t) {
    if (n == 0) return 0;
    BfsBufs &b = bfs_bufs(n);
    bfs_omp(b.g, 0, b.dist.data(), t);
    return bfs_checksum(b.dist.data(), n);
}

// --- variantele pe thread pool-ul propriu (reduce_pool, scan_pool, msort_pool, matmul*_pool, bfs_pool).
// Trebuie inclus dupa adaptoarele de mai sus: foloseste bufferele si checksum-urile lor.
#include "bench_pool.h"

// "sort": baseline = merge sort secvential propriu (masoara scalarea algoritmului).
// "sort_vs_std": baseline = std::sort (masoara daca merita fata de biblioteca standard).
// "msort", "msort_pm", "msort_pm_vs_std": la fel, pentru src/msort.cpp (variant = "omp" / "omp_pm").
// "*_pool": aceiasi algoritmi pe thread pool-ul propriu (variant = "pool").
// "matmul_blocked_vs_naive": baseline = naiv secvential, paralel = blocked (castigul total).
// La sort, GB/s nu masoara trafic real de memorie, ci debit de elemente x 4 B; nu il compara cu reduce/scan.
static const std::vector<Algo> &registry() {
    static const std::vector<Algo> r = {
        {"reduce", "omp", reduce_seq_adapter, reduce_omp_adapter, 4},
        {"scan", "omp", scan_seq_adapter, scan_omp_adapter, 12},
        {"sort", "omp", sort_seq_adapter, sort_omp_adapter, 4},
        {"sort_vs_std", "omp", std_sort_adapter, sort_omp_adapter, 4},
        {"msort", "omp", msort_seq_adapter, msort_omp_adapter, 4},
        {"msort_pm", "omp_pm", msort_seq_adapter, msort_pm_adapter, 4},
        {"msort_pm_vs_std", "omp_pm", std_sort_adapter, msort_pm_adapter, 4},
        {"matmul", "omp", matmul_naive_seq_adapter, matmul_naive_omp_adapter, 0, "GFLOP/s", 1e9, matmul_work},
        {"matmul_blocked", "omp", matmul_blocked_seq_adapter, matmul_blocked_omp_adapter, 0, "GFLOP/s", 1e9,
         matmul_work},
        {"matmul_blocked_vs_naive", "omp", matmul_naive_seq_adapter, matmul_blocked_omp_adapter, 0, "GFLOP/s", 1e9,
         matmul_work},
        {"bfs", "omp", bfs_seq_adapter, bfs_omp_adapter, 0, "MTEPS", 1e6, bfs_work},
        // --- thread pool propriu (work stealing)
        {"reduce_pool", "pool", reduce_seq_adapter, reduce_pool_adapter, 4},
        {"scan_pool", "pool", scan_seq_adapter, scan_pool_adapter, 12},
        {"msort_pool", "pool", msort_seq_adapter, msort_pool_adapter, 4},
        {"msort_pool_vs_std", "pool", std_sort_adapter, msort_pool_adapter, 4},
        {"matmul_pool", "pool", matmul_naive_seq_adapter, matmul_naive_pool_adapter, 0, "GFLOP/s", 1e9, matmul_work},
        {"matmul_blocked_pool", "pool", matmul_blocked_seq_adapter, matmul_blocked_pool_adapter, 0, "GFLOP/s", 1e9,
         matmul_work},
        {"matmul_blocked_pool_vs_naive", "pool", matmul_naive_seq_adapter, matmul_blocked_pool_adapter, 0, "GFLOP/s",
         1e9, matmul_work},
        {"bfs_pool", "pool", bfs_seq_adapter, bfs_pool_adapter, 0, "MTEPS", 1e6, bfs_work},
    };
    return r;
}

// ---------------------------------------------------------------- argumente
struct Args {
    std::string algo = "all";
    std::string sizes = "1e6,1e7";
    std::string threads = "auto";
    std::string scaling = "strong";  // strong | weak
    std::string out = "results/bench.csv";
    std::string cpu = "unknown";
    std::string note;
    int runs = 10;
    int warmup = 2;
    double min_sample_ms = 2.0;  // proba minima; apelurile mai scurte se repeta intern
    int physical_cores = 0;  // 0 = necunoscut
    uint64_t seed = 12345;
    size_t max_mem_mb = 4096;
};

static void usage() {
    std::puts(
        "Utilizare: bench [optiuni]\n"
        "  --algo NAME|all        algoritmul (implicit: all)\n"
        "                         reduce, scan, sort, sort_vs_std, msort, msort_pm, msort_pm_vs_std,\n"
        "                         matmul, matmul_blocked, matmul_blocked_vs_naive, bfs\n"
        "                         pe thread pool propriu: reduce_pool, scan_pool, msort_pool, msort_pool_vs_std,\n"
        "                         matmul_pool, matmul_blocked_pool, matmul_blocked_pool_vs_naive, bfs_pool\n"
        "  --sizes 1e6,1e7,...    dimensiuni de input (in weak scaling: dimensiunea per thread)\n"
        "                         matmul*: n = N*N (1e6 -> 1000x1000); bfs: n = noduri (4n muchii)\n"
        "  --threads auto|1,2,4   numar de thread-uri (auto = 1,2,4,...,max logice)\n"
        "  --scaling strong|weak  strong: n fix; weak: n = baza * thread-uri (nu pentru matmul)\n"
        "  --runs N               rulari masurate (implicit 10)\n"
        "  --warmup N             rulari de incalzire (implicit 2)\n"
        "  --min-sample-ms X      durata minima a unei probe, in ms (implicit 2; apelurile scurte se repeta)\n"
        "  --seed N               seed generator date (implicit 12345)\n"
        "  --out FILE.csv         fisier de iesire (se scrie si FILE.csv.meta.txt)\n"
        "  --physical-cores N     nuclee fizice (doar notat in metadate / grafice)\n"
        "  --cpu \"nume\"           numele procesorului (doar notat)\n"
        "  --note \"text\"          comentariu liber, salvat in metadate\n"
        "  --max-mem-mb N         sare peste configuratiile care depasesc memoria (implicit 4096)");
}

static bool parse_args(int argc, char **argv, Args &a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](std::string &dst) {
            if (i + 1 >= argc) { std::fprintf(stderr, "lipseste valoarea pentru %s\n", k.c_str()); return false; }
            dst = argv[++i];
            return true;
        };
        std::string v;
        if (k == "--help" || k == "-h") { usage(); return false; }
        else if (k == "--algo") { if (!next(a.algo)) return false; }
        else if (k == "--sizes") { if (!next(a.sizes)) return false; }
        else if (k == "--threads") { if (!next(a.threads)) return false; }
        else if (k == "--scaling") { if (!next(a.scaling)) return false; }
        else if (k == "--out") { if (!next(a.out)) return false; }
        else if (k == "--cpu") { if (!next(a.cpu)) return false; }
        else if (k == "--note") { if (!next(a.note)) return false; }
        else if (k == "--runs") { if (!next(v)) return false; a.runs = std::atoi(v.c_str()); }
        else if (k == "--warmup") { if (!next(v)) return false; a.warmup = std::atoi(v.c_str()); }
        else if (k == "--min-sample-ms") { if (!next(v)) return false; a.min_sample_ms = std::atof(v.c_str()); }
        else if (k == "--physical-cores") { if (!next(v)) return false; a.physical_cores = std::atoi(v.c_str()); }
        else if (k == "--seed") { if (!next(v)) return false; a.seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10); }
        else if (k == "--max-mem-mb") { if (!next(v)) return false; a.max_mem_mb = (size_t)std::strtoull(v.c_str(), nullptr, 10); }
        else { std::fprintf(stderr, "optiune necunoscuta: %s\n", k.c_str()); usage(); return false; }
    }
    if (a.runs < 1) a.runs = 1;
    if (a.warmup < 0) a.warmup = 0;
    if (a.scaling != "strong" && a.scaling != "weak") { std::fprintf(stderr, "--scaling trebuie sa fie strong sau weak\n"); return false; }
    return true;
}

// ---------------------------------------------------------------- metadate
static bool is_optimized_build() {
#if defined(__OPTIMIZE__) || (defined(_MSC_VER) && defined(NDEBUG))
    return true;
#else
    return false;
#endif
}

static const char *env_or(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "(nesetat)";
}

static void write_metadata(const Args &a, const std::vector<int> &threads, const std::vector<size_t> &sizes, FILE *f) {
    char ts[64];
    const std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    std::fprintf(f, "data_rulare: %s\n", ts);
#if defined(_WIN32)
    std::fprintf(f, "os: Windows\n");
#elif defined(__linux__)
    std::fprintf(f, "os: Linux\n");
#elif defined(__APPLE__)
    std::fprintf(f, "os: macOS\n");
#endif
#if defined(__clang__)
    std::fprintf(f, "compilator: Clang %s\n", __clang_version__);
#elif defined(__GNUC__)
    std::fprintf(f, "compilator: GCC %s\n", __VERSION__);
#elif defined(_MSC_VER)
    std::fprintf(f, "compilator: MSVC %d\n", _MSC_VER);
#endif
    std::fprintf(f, "build_optimizat: %s\n", is_optimized_build() ? "da" : "NU (Debug - rezultatele nu sunt valide)");
#ifdef _OPENMP
    std::fprintf(f, "openmp: %d\n", _OPENMP);
#else
    std::fprintf(f, "openmp: indisponibil\n");
#endif
    std::fprintf(f, "cpu: %s\n", a.cpu.c_str());
    std::fprintf(f, "nuclee_fizice: %d\n", a.physical_cores);
    std::fprintf(f, "thread_uri_logice: %d\n", bench::hardware_threads());
    std::fprintf(f, "OMP_PROC_BIND: %s\n", env_or("OMP_PROC_BIND"));
    std::fprintf(f, "OMP_PLACES: %s\n", env_or("OMP_PLACES"));
    std::fprintf(f, "OMP_NUM_THREADS: %s\n", env_or("OMP_NUM_THREADS"));
    std::fprintf(f, "scaling: %s\n", a.scaling.c_str());
    std::fprintf(f, "runs: %d\nwarmup: %d\nmin_sample_ms: %.2f\nseed: %llu\n", a.runs, a.warmup, a.min_sample_ms, (unsigned long long)a.seed);
    std::fprintf(f, "sizes:");
    for (size_t s : sizes) std::fprintf(f, " %zu", s);
    std::fprintf(f, "\nthreads:");
    for (int t : threads) std::fprintf(f, " %d", t);
    std::fprintf(f, "\nnota: %s\n", a.note.c_str());
}

// ---------------------------------------------------------------- iesire
// Coloanele rate / rate_unit sunt adaugate la SFARSIT (GFLOP/s, MTEPS); raman goale pentru
// algoritmii fara metrica proprie, ca scripturile care citesc coloanele vechi sa mearga neschimbat.
static const char *CSV_HEADER =
    "algo,variant,scaling,n,threads,runs,median_ms,mean_ms,min_ms,max_ms,stddev_ms,"
    "speedup,efficiency,speedup_vs_t1,weak_efficiency,gb_per_s,rate,rate_unit\n";

static void emit(FILE *csv, const Algo &al, const char *variant, const char *scaling, size_t n, int t,
                 int runs, const bench::Stats &s, double speedup, double eff, double sp_t1, double weak_eff) {
    const double gbps = (double)n * al.bytes_per_elem / (s.median * 1e-3) / 1e9;
    const double rate = al.work ? al.work(n) / (s.median * 1e-3) / al.rate_div : -1.0;
    std::fprintf(csv, "%s,%s,%s,%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,", al.name, variant, scaling, n, t, runs,
                 s.median, s.mean, s.min, s.max, s.stddev, speedup, eff);
    if (sp_t1 >= 0) std::fprintf(csv, "%.4f", sp_t1);
    std::fputc(',', csv);
    if (weak_eff >= 0) std::fprintf(csv, "%.4f", weak_eff);
    std::fprintf(csv, ",%.3f", gbps);
    if (rate >= 0) std::fprintf(csv, ",%.3f,%s\n", rate, al.rate_unit);
    else std::fputs(",,\n", csv);
    std::fflush(csv);

    std::printf("%-8s %-4s n=%-11zu t=%-3d median=%9.3f ms  sd=%7.3f  speedup=%5.2fx  eff=%5.1f%%", al.name, variant, n, t,
                s.median, s.stddev, speedup, eff * 100.0);
    if (sp_t1 >= 0) std::printf("  vs_t1=%5.2fx", sp_t1);
    if (weak_eff >= 0) std::printf("  weak_eff=%5.1f%%", weak_eff * 100.0);
    if (rate >= 0) std::printf("  %8.2f %s\n", rate, al.rate_unit);
    else std::printf("  %6.2f GB/s\n", gbps);
    std::fflush(stdout);
}

static bool fits_in_memory(size_t n, size_t max_mb) {
    return (n * sizeof(int)) / (1024.0 * 1024.0) <= (double)max_mb;
}

// ---------------------------------------------------------------- rulare unui algoritm
static int run_algo(const Algo &al, const Args &args, const std::vector<size_t> &sizes, const std::vector<int> &threads,
                    FILE *csv) {
    const bool weak = args.scaling == "weak";

    auto time_seq = [&](const std::vector<int> &d) {
        return bench::measure([&] { return al.seq(d.data(), d.size()); }, args.runs, args.warmup, args.min_sample_ms);
    };
    auto time_par = [&](const std::vector<int> &d, int t) {
        return bench::measure([&] { return al.par(d.data(), d.size(), t); }, args.runs, args.warmup, args.min_sample_ms);
    };
    // verifica ca varianta paralela da acelasi rezultat ca cea secventiala
    auto check = [&](const std::vector<int> &d, int t) -> bool {
        const int64_t ref = al.seq(d.data(), d.size());
        const int64_t got = al.par(d.data(), d.size(), t);
        if (ref == got) return true;
        std::fprintf(stderr, "EROARE: %s/%s da rezultat gresit (n=%zu, t=%d): seq=%lld par=%lld\n", al.name, al.variant,
                     d.size(), t, (long long)ref, (long long)got);
        return false;
    };

    for (size_t base : sizes) {
        if (!weak) {
            if (!fits_in_memory(base, args.max_mem_mb)) {
                std::printf("-- sar peste n=%zu (depaseste --max-mem-mb)\n", base);
                continue;
            }
            const std::vector<int> data = bench::generate_data(base, args.seed);
            // baseline secvential masurat O SINGURA DATA per dimensiune: toate speedup-urile il folosesc pe acesta
            const bench::Stats seq = time_seq(data);
            emit(csv, al, "seq", "strong", base, 1, args.runs, seq, 1.0, 1.0, -1.0, -1.0);
            // referinta pentru speedup_vs_t1: varianta paralela cu 1 thread
            if (!check(data, 1)) return 2;
            const bench::Stats t1 = time_par(data, 1);
            for (int t : threads) {
                if (!check(data, t)) return 2;
                const bench::Stats par = (t == 1) ? t1 : time_par(data, t);
                const double sp = seq.median / par.median;
                emit(csv, al, al.variant, "strong", base, t, args.runs, par, sp, sp / t, t1.median / par.median, -1.0);
            }
        } else {
            // weak scaling: n = base * t; referinta = varianta paralela cu 1 thread pe n = base
            if (!fits_in_memory(base, args.max_mem_mb)) continue;
            double t1_ms = 0;
            {
                const std::vector<int> d1 = bench::generate_data(base, args.seed);
                t1_ms = time_par(d1, 1).median;
            }
            for (int t : threads) {
                const size_t n = base * (size_t)t;
                if (!fits_in_memory(n, args.max_mem_mb)) {
                    std::printf("-- sar peste n=%zu, t=%d (depaseste --max-mem-mb)\n", n, t);
                    continue;
                }
                const std::vector<int> data = bench::generate_data(n, args.seed);
                if (!check(data, t)) return 2;
                const bench::Stats seq = time_seq(data);
                const bench::Stats par = time_par(data, t);
                const double sp = seq.median / par.median;
                emit(csv, al, al.variant, "weak", n, t, args.runs, par, sp, sp / t, -1.0, t1_ms / par.median);
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    Args args;
    if (!parse_args(argc, argv, args)) return 1;

    const int hw = bench::hardware_threads();
    const std::vector<size_t> sizes = bench::parse_sizes(args.sizes);
    const std::vector<int> threads = bench::parse_threads(args.threads, hw);
    if (sizes.empty() || threads.empty()) { std::fprintf(stderr, "sizes/threads goale\n"); return 1; }

    if (!is_optimized_build())
        std::printf("\n*** ATENTIE: build fara optimizari (Debug). Rezultatele NU sunt valide pentru benchmark. ***\n"
                    "*** Foloseste profilul Release (-O3).                                               ***\n\n");

    std::printf("thread-uri logice: %d | nuclee fizice: %d | scaling: %s | runs=%d warmup=%d seed=%llu\n\n", hw,
                args.physical_cores, args.scaling.c_str(), args.runs, args.warmup, (unsigned long long)args.seed);

    FILE *csv = std::fopen(args.out.c_str(), "w");
    if (!csv) { std::fprintf(stderr, "nu pot scrie %s (exista folderul?)\n", args.out.c_str()); return 1; }
    std::fputs(CSV_HEADER, csv);

    int rc = 0;
    bool found = false;
    for (const Algo &al : registry()) {
        if (args.algo != "all" && args.algo != al.name) continue;
        found = true;
        rc = run_algo(al, args, sizes, threads, csv);
        if (rc) break;
    }
    std::fclose(csv);
    if (!found) { std::fprintf(stderr, "algoritm necunoscut: %s\n", args.algo.c_str()); return 1; }

    const std::string meta_path = args.out + ".meta.txt";
    if (FILE *m = std::fopen(meta_path.c_str(), "w")) {
        write_metadata(args, threads, sizes, m);
        std::fclose(m);
    }
    if (rc == 0) std::printf("\nscris: %s si %s\n", args.out.c_str(), meta_path.c_str());
    return rc;
}