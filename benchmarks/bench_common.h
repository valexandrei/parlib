// Utilitare comune pentru benchmark: statistici, generare date, cronometrare, parsare liste.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace bench {

struct Stats {
    double median = 0, mean = 0, min = 0, max = 0, stddev = 0;
};

inline Stats compute_stats(std::vector<double> v) {
    Stats s;
    std::sort(v.begin(), v.end());
    const size_t k = v.size();
    s.min = v.front();
    s.max = v.back();
    s.median = (k % 2) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / (double)k;
    double sq = 0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stddev = k > 1 ? std::sqrt(sq / (double)(k - 1)) : 0.0;
    return s;
}

// Seed fix => date reproductibile. Valori mici, ca suma pe 1e9 elemente sa nu depaseasca int64.
inline std::vector<int> generate_data(size_t n, uint64_t seed) {
    std::vector<int> a(n);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> d(-1000, 1000);
    for (auto &x : a) x = d(rng);
    return a;
}

// Rezultatul fiecarei rulari se scrie aici, ca sa nu poata compilatorul sa elimine apelul.
inline volatile int64_t &sink() {
    static volatile int64_t s = 0;
    return s;
}

// f() returneaza un int64_t (checksum). Timpul masurat e doar apelul, fara generare/alocare de date.
// Pentru apeluri foarte scurte (sub min_sample_ms) fiecare proba cronometreaza mai multe apeluri la rand
// si imparte la numarul lor, ca sa nu masuram rezolutia ceasului. reps_out primeste numarul de apeluri/proba.
template <class F>
Stats measure(F &&f, int runs, int warmup, double min_sample_ms = 0.0, int *reps_out = nullptr) {
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < warmup; ++i) sink() = f();

    int reps = 1;
    if (min_sample_ms > 0) {
        const auto c0 = clock::now();
        sink() = f();
        const auto c1 = clock::now();
        const double one = std::chrono::duration<double, std::milli>(c1 - c0).count();
        if (one <= 0) reps = 1000;
        else if (one < min_sample_ms) reps = (int)std::min(1000.0, std::ceil(min_sample_ms / one));
    }
    if (reps_out) *reps_out = reps;

    std::vector<double> t;
    t.reserve((size_t)runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = clock::now();
        int64_t r = 0;
        for (int k = 0; k < reps; ++k) r = f();
        const auto t1 = clock::now();
        sink() = r;
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / reps);
    }
    return compute_stats(t);
}

inline std::vector<std::string> split(const std::string &s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) out.push_back(item);
    return out;
}

// "1e6,1e7,50000" -> {1000000, 10000000, 50000}
inline std::vector<size_t> parse_sizes(const std::string &s) {
    std::vector<size_t> out;
    for (const auto &tok : split(s)) out.push_back((size_t)std::llround(std::strtod(tok.c_str(), nullptr)));
    return out;
}

inline std::vector<int> parse_threads(const std::string &s, int hw) {
    std::vector<int> out;
    if (s == "auto") {  // 1, 2, 4, ... si numarul maxim de thread-uri logice
        for (int t = 1; t < hw; t *= 2) out.push_back(t);
        out.push_back(hw);
    } else {
        for (const auto &tok : split(s)) out.push_back(std::max(1, std::atoi(tok.c_str())));
    }
    return out;
}

inline int hardware_threads() {
    const unsigned h = std::thread::hardware_concurrency();
    return h ? (int)h : 1;
}

}  // namespace bench