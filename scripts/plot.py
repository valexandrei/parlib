#!/usr/bin/env python3
"""Genereaza grafice din CSV-ul produs de ./bench. Nu masoara nimic, doar deseneaza.

Utilizare:
    python scripts/plot.py results/reduce.csv            # grafice in results/plots/
    python scripts/plot.py results/reduce.csv --out docs/img
Necesita: matplotlib (pip install matplotlib)
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("n", "threads", "runs"):
                r[k] = int(r[k])
            for k in ("median_ms", "min_ms", "max_ms", "stddev_ms", "speedup", "efficiency", "gb_per_s"):
                r[k] = float(r[k])
            r["weak_efficiency"] = float(r["weak_efficiency"]) if r["weak_efficiency"] else None
            r["speedup_vs_t1"] = float(r.get("speedup_vs_t1") or "nan")
            rows.append(r)
    return rows


def read_meta(path):
    meta = {}
    p = path + ".meta.txt"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
    return meta


def subtitle(meta):
    parts = [meta.get("cpu"), meta.get("compilator"),
             f"{meta.get('nuclee_fizice', '?')} nuclee fizice / {meta.get('thread_uri_logice', '?')} logice"]
    return " | ".join(p for p in parts if p and p != "unknown")


def mark_physical(ax, meta):
    try:
        pc = int(meta.get("nuclee_fizice", 0))
    except ValueError:
        pc = 0
    if pc > 0:
        ax.axvline(pc, color="gray", linestyle=":", linewidth=1)
        ax.annotate("nuclee fizice", (pc, ax.get_ylim()[1]), rotation=90, va="top", ha="right",
                    fontsize=8, color="gray")


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("scris", p)


def plot_strong(rows, meta, outdir, algo):
    par = [r for r in rows if r["variant"] != "seq"]
    seq = {r["n"]: r for r in rows if r["variant"] == "seq"}
    by_n = defaultdict(list)
    for r in par:
        by_n[r["n"]].append(r)
    sub = subtitle(meta)

    # 1) speedup vs thread-uri
    fig, ax = plt.subplots(figsize=(7, 5))
    max_t = 1
    for n, rs in sorted(by_n.items()):
        rs.sort(key=lambda r: r["threads"])
        max_t = max(max_t, rs[-1]["threads"])
        ax.plot([r["threads"] for r in rs], [r["speedup"] for r in rs], marker="o", label=f"n={n:.0e}")
    ax.plot([1, max_t], [1, max_t], "k--", linewidth=1, label="ideal")
    ax.set_xlabel("thread-uri"); ax.set_ylabel("speedup fata de secvential")
    ax.set_title(f"{algo}: speedup (strong scaling)\n{sub}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend()
    mark_physical(ax, meta)
    save(fig, outdir, f"{algo}_speedup.png")

    # 1b) speedup fata de varianta paralela cu 1 thread (scalare "pura", fara diferente de cod generat)
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, rs in sorted(by_n.items()):
        ax.plot([r["threads"] for r in rs], [r["speedup_vs_t1"] for r in rs], marker="o", label=f"n={n:.0e}")
    ax.plot([1, max_t], [1, max_t], "k--", linewidth=1, label="ideal")
    ax.set_xlabel("thread-uri"); ax.set_ylabel("speedup fata de omp cu 1 thread")
    ax.set_title(f"{algo}: speedup vs. 1 thread (strong scaling)\n{sub}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend()
    mark_physical(ax, meta)
    save(fig, outdir, f"{algo}_speedup_vs_t1.png")

    # 2) eficienta
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, rs in sorted(by_n.items()):
        ax.plot([r["threads"] for r in rs], [r["efficiency"] * 100 for r in rs], marker="o", label=f"n={n:.0e}")
    ax.axhline(100, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("thread-uri"); ax.set_ylabel("eficienta (%)")
    ax.set_title(f"{algo}: eficienta = speedup / thread-uri\n{sub}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend()
    mark_physical(ax, meta)
    save(fig, outdir, f"{algo}_efficiency.png")

    # 3) timp vs n (crossover seq/paralel), log-log
    fig, ax = plt.subplots(figsize=(7, 5))
    ns = sorted(seq)
    ax.plot(ns, [seq[n]["median_ms"] for n in ns], "k-o", label="secvential")
    threads = sorted({r["threads"] for r in par})
    for t in threads:
        pts = sorted((r["n"], r["median_ms"]) for r in par if r["threads"] == t)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"{t} thread-uri")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n (elemente)"); ax.set_ylabel("timp median (ms)")
    ax.set_title(f"{algo}: timp vs dimensiune\n{sub}", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend()
    save(fig, outdir, f"{algo}_time_vs_n.png")

    # 4) latime de banda efectiva (GB/s): arata cand algoritmul e limitat de memorie
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, rs in sorted(by_n.items()):
        ax.plot([r["threads"] for r in rs], [r["gb_per_s"] for r in rs], marker="o", label=f"n={n:.0e}")
    ax.set_xlabel("thread-uri"); ax.set_ylabel("GB/s procesati")
    ax.set_title(f"{algo}: latime de banda efectiva\n{sub}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend()
    mark_physical(ax, meta)
    save(fig, outdir, f"{algo}_bandwidth.png")


def plot_weak(rows, meta, outdir, algo):
    par = [r for r in rows if r["variant"] != "seq" and r["weak_efficiency"] is not None]
    fig, ax = plt.subplots(figsize=(7, 5))
    ts = sorted({r["threads"] for r in par})
    ax.plot(ts, [100] * len(ts), "k--", linewidth=1, label="ideal")
    base_of = lambda r: r["n"] // r["threads"]
    for b in sorted({base_of(r) for r in par}):
        rs = sorted((r for r in par if base_of(r) == b), key=lambda r: r["threads"])
        ax.plot([r["threads"] for r in rs], [r["weak_efficiency"] * 100 for r in rs], marker="o",
                label=f"{b:.0e} elem/thread")
    ax.set_xlabel("thread-uri"); ax.set_ylabel("eficienta weak scaling (%)")
    ax.set_title(f"{algo}: weak scaling (n creste cu nr. de thread-uri)\n{subtitle(meta)}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend()
    mark_physical(ax, meta)
    save(fig, outdir, f"{algo}_weak.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    rows = read_csv(a.csv)
    meta = read_meta(a.csv)
    if meta.get("build_optimizat", "").startswith("NU"):
        print("ATENTIE: CSV-ul vine dintr-un build Debug; graficele nu sunt valide.")
    for algo in sorted({r["algo"] for r in rows}):
        sub = [r for r in rows if r["algo"] == algo]
        if sub[0]["scaling"] == "weak":
            plot_weak(sub, meta, a.out, algo)
        else:
            plot_strong(sub, meta, a.out, algo)


if __name__ == "__main__":
    main()