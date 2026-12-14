// Benchmark parlib (nivel 2+): strong/weak scaling, speedup, eficienta, latime de banda,
// verificare de corectitudine, metadate despre masina. Cronometrarea ramane 100% in C++.
//
// Exemplu:
//   ./bench --algo reduce --sizes 1e6,1e7,1e8 --threads auto --runs 10 --out results/reduce.csv
//           --physical-cores 4 --cpu "Intel i7-xxxx"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "bench_common.h"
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
    const char *variant;  // "omp", "threads", ...
    int64_t (*seq)(const int *, size_t);
    int64_t (*par)(const int *, size_t, int);
    int bytes_per_elem;  // trafic util de memorie pe element, folosit pentru GB/s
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
// Corectitudinea completa e verificata in tests/test_sort.cpp.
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
// std::sort ca baseline secvential (pentru algoritmul "sort_vs_std")
static int64_t std_sort_adapter(const int *a, size_t n) {
    if (n == 0) return 0;
    SortBufs &b = sort_bufs(n);
    std::memcpy(b.work.data(), a, n * sizeof(int));
    std::sort(b.work.begin(), b.work.begin() + (std::ptrdiff_t)n);
    return sort_checksum(b.work.data(), n);
}

// "sort": baseline = merge sort secvential propriu (masoara scalarea algoritmului).
// "sort_vs_std": baseline = std::sort (masoara daca merita fata de biblioteca standard).
// La sort, GB/s nu masoara trafic real de memorie, ci debit de elemente x 4 B; nu il compara cu reduce/scan.
static const std::vector<Algo> &registry() {
    static const std::vector<Algo> r = {
        {"reduce", "omp", reduce_seq_adapter, reduce_omp_adapter, 4},
        {"scan", "omp", scan_seq_adapter, scan_omp_adapter, 12},
        {"sort", "omp", sort_seq_adapter, sort_omp_adapter, 4},
        {"sort_vs_std", "omp", std_sort_adapter, sort_omp_adapter, 4},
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
        "  --sizes 1e6,1e7,...    dimensiuni de input (in weak scaling: dimensiunea per thread)\n"
        "  --threads auto|1,2,4   numar de thread-uri (auto = 1,2,4,...,max logice)\n"
        "  --scaling strong|weak  strong: n fix; weak: n = baza * thread-uri\n"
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
static const char *CSV_HEADER =
    "algo,variant,scaling,n,threads,runs,median_ms,mean_ms,min_ms,max_ms,stddev_ms,"
    "speedup,efficiency,speedup_vs_t1,weak_efficiency,gb_per_s\n";

static void emit(FILE *csv, const Algo &al, const char *variant, const char *scaling, size_t n, int t,
                 int runs, const bench::Stats &s, double speedup, double eff, double sp_t1, double weak_eff) {
    const double gbps = (double)n * al.bytes_per_elem / (s.median * 1e-3) / 1e9;
    std::fprintf(csv, "%s,%s,%s,%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,", al.name, variant, scaling, n, t, runs,
                 s.median, s.mean, s.min, s.max, s.stddev, speedup, eff);
    if (sp_t1 >= 0) std::fprintf(csv, "%.4f", sp_t1);
    std::fputc(',', csv);
    if (weak_eff >= 0) std::fprintf(csv, "%.4f", weak_eff);
    std::fprintf(csv, ",%.3f\n", gbps);
    std::fflush(csv);

    std::printf("%-8s %-4s n=%-11zu t=%-3d median=%9.3f ms  sd=%7.3f  speedup=%5.2fx  eff=%5.1f%%", al.name, variant, n, t,
                s.median, s.stddev, speedup, eff * 100.0);
    if (sp_t1 >= 0) std::printf("  vs_t1=%5.2fx", sp_t1);
    if (weak_eff >= 0) std::printf("  weak_eff=%5.1f%%", weak_eff * 100.0);
    std::printf("  %6.2f GB/s\n", gbps);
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
