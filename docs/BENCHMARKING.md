# Benchmarking

Tot ce e masurat ruleaza in C++ (`std::chrono::steady_clock`, in jurul apelului algoritmului).
Python (`scripts/plot.py`) doar citeste CSV-ul si deseneaza.

## Rulare

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bench --algo reduce --sizes 1e5,1e6,1e7,1e8 --threads auto --runs 10 \
              --out results/reduce.csv --physical-cores 8 --cpu "numele procesorului"
python scripts/plot.py results/reduce.csv
```

`--threads auto` = 1, 2, 4, ... pana la numarul de thread-uri logice.
Weak scaling: `--scaling weak --sizes 1e7` (n = 1e7 * nr. de thread-uri).

## Ce se masoara

| Coloana | Semnificatie |
|---|---|
| `median_ms`, `min_ms`, `max_ms`, `stddev_ms` | statistici pe `--runs` rulari (dupa `--warmup` incalziri) |
| `speedup` | `T_seq / T_par` pe acelasi input |
| `efficiency` | `speedup / thread-uri` (1.0 = scalare perfecta) |
| `weak_efficiency` | doar in weak scaling: `T_par(1 thread, n=baza) / T_par(t thread-uri, n=baza*t)` |
| `gb_per_s` | `n * 4 bytes / timp`; arata cand algoritmul e limitat de memorie, nu de CPU |

## Reguli de corectitudine a masuratorii

- Inainte de masurare, rezultatul paralel e comparat cu cel secvential; la diferenta programul se opreste.
- Rezultatul fiecarei rulari merge intr-un `volatile` (compilatorul nu poate elimina apelul).
- Generarea datelor si alocarea nu intra in timp. Seed fix => aceleasi date la fiecare rulare.
- Programul avertizeaza daca e compilat fara optimizari (Debug). Rezultatele din Debug nu se folosesc.
- Pentru fiecare CSV se scrie `*.csv.meta.txt` (compilator, OpenMP, CPU, nuclee, variabile `OMP_*`).

## Reducerea zgomotului (optional)

```
# Linux / WSL / Git Bash
OMP_PROC_BIND=close OMP_PLACES=cores ./build/bench ...
# PowerShell
$env:OMP_PROC_BIND="close"; $env:OMP_PLACES="cores"; .\build\bench.exe ...
```

Inchide alte programe, conecteaza laptopul la priza si lasa pauze intre rulari lungi (throttling termic).
Peste numarul de nuclee fizice, hyper-threading nu da scalare liniara; linia punctata din grafice marcheaza limita.

## Adaugarea unui algoritm

In `benchmarks/bench.cpp`: doua adaptoare (`seq` si `par`, ambele intorc un checksum `int64_t`)
si o linie in `registry()`. Restul (verificare, statistici, CSV, grafice) merge automat.
