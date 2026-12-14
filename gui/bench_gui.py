#!/usr/bin/env python3
"""Interfata Tkinter pentru benchmark-ul parlib.

UI-ul NU masoara nimic: doar construieste linia de comanda pentru executabilul C++ `bench`,
il porneste ca proces separat si afiseaza output-ul. Toata cronometrarea ramane in C++.

Rulare (din radacina proiectului):   python gui/bench_gui.py
Necesita doar Python 3 cu Tkinter (vine cu instalarea standard pe Windows/macOS).
Optional: psutil (detectare nuclee fizice), matplotlib (pentru graficele din scripts/plot.py).
"""
import os
import queue
import shlex
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WIN else 0

ALGOS = ["reduce", "scan", "sort", "sort_vs_std", "all"]
# octeti de memorie necesari per element (intrare + buffere), pentru estimarea de memorie
MEM_BYTES = {"reduce": 4, "scan": 12, "sort": 12, "sort_vs_std": 12, "all": 12}


# ---------------------------------------------------------------- detectare hardware
def detect_logical():
    return os.cpu_count() or 1


def detect_physical():
    try:
        import psutil  # type: ignore

        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    try:
        if IS_WIN:
            out = subprocess.check_output(["wmic", "cpu", "get", "NumberOfCores"], text=True,
                                          creationflags=NO_WINDOW, timeout=8, stderr=subprocess.DEVNULL)
            nums = [int(x) for x in out.split() if x.isdigit()]
            if nums:
                return sum(nums)
        elif sys.platform.startswith("linux"):
            out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True, timeout=8,
                                          stderr=subprocess.DEVNULL)
            pairs = {ln for ln in out.splitlines() if ln and not ln.startswith("#")}
            if pairs:
                return len(pairs)
        elif sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=8)
            return int(out.strip())
    except Exception:
        pass
    return 0


def detect_cpu_name():
    try:
        if IS_WIN:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if ln.lower().startswith("model name"):
                        return ln.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                           timeout=8).strip()
    except Exception:
        pass
    import platform

    return platform.processor() or ""


def candidate_exes():
    name = "bench.exe" if IS_WIN else "bench"
    dirs = ["cmake-build-release", "build/Release", "build", "cmake-build-relwithdebinfo", "cmake-build-debug"]
    return [ROOT / d / name for d in dirs]


def find_default_exe():
    for p in candidate_exes():
        if p.exists():
            return str(p)
    return str(candidate_exes()[0])


def thread_presets(logical, physical):
    vals, t = set(), 1
    while t <= logical:
        vals.add(t)
        t *= 2
    vals.add(logical)
    if physical:
        vals.add(physical)
    return sorted(vals)


def parse_number_list(text, what):
    out = []
    for tok in text.replace(";", ",").replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = float(tok)
        except ValueError:
            raise ValueError(f"{what}: valoare invalida '{tok}'")
        if v < 1 or v != int(v):
            raise ValueError(f"{what}: '{tok}' trebuie sa fie un intreg pozitiv (se accepta 1e6)")
        out.append(int(v))
    return out


def open_path(path):
    path = str(path)
    if IS_WIN:
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ---------------------------------------------------------------- aplicatia
class App:
    def __init__(self, root):
        self.root = root
        root.title("parlib - benchmark")
        root.minsize(820, 720)

        self.logical = detect_logical()
        self.physical = detect_physical()
        self.q = queue.Queue()
        self.proc = None
        self.last_csv = None
        self._busy = False

        self.exe = tk.StringVar(value=find_default_exe())
        self.algo = tk.StringVar(value="reduce")
        self.sizes = tk.StringVar(value="1e6,1e7,1e8")
        self.scaling = tk.StringVar(value="strong")
        self.runs = tk.StringVar(value="10")
        self.warmup = tk.StringVar(value="2")
        self.phys = tk.StringVar(value=str(self.physical))
        self.cpu = tk.StringVar(value=detect_cpu_name())
        self.note = tk.StringVar(value="")
        self.max_mem = tk.StringVar(value="4096")
        self.bind_var = tk.StringVar(value="(implicit)")
        self.places_var = tk.StringVar(value="(implicit)")
        self.auto_out = tk.BooleanVar(value=True)
        self.out = tk.StringVar(value="results/reduce_strong.csv")
        self.custom_threads = tk.StringVar(value="")
        self.thread_vars = {}

        self._build_ui()
        for var in (self.exe, self.algo, self.sizes, self.scaling, self.runs, self.warmup, self.phys, self.cpu,
                    self.note, self.max_mem, self.bind_var, self.places_var, self.out, self.custom_threads):
            var.trace_add("write", lambda *_: self._on_change())
        self.auto_out.trace_add("write", lambda *_: self._on_change())
        self._on_change()
        self.root.after(60, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ constructie UI
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        main = ttk.Frame(self.root, padding=6)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(5, weight=1)

        # 1) program
        f = ttk.LabelFrame(main, text="Executabil bench (compilat in Release)")
        f.grid(row=0, column=0, sticky="ew", **pad)
        f.columnconfigure(0, weight=1)
        ttk.Entry(f, textvariable=self.exe).grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        ttk.Button(f, text="Alege...", command=self._browse_exe).grid(row=0, column=1, padx=6)

        # 2) algoritm si date
        f = ttk.LabelFrame(main, text="Algoritm si date")
        f.grid(row=1, column=0, sticky="ew", **pad)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Algoritm").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        ttk.Combobox(f, textvariable=self.algo, values=ALGOS, state="readonly", width=16).grid(
            row=0, column=1, sticky="w", pady=3)
        ttk.Label(f, text="Dimensiuni (n)").grid(row=1, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(f, textvariable=self.sizes).grid(row=1, column=1, sticky="ew", padx=(0, 6), pady=3)
        ttk.Label(f, text="Scalare").grid(row=2, column=0, sticky="w", padx=6, pady=3)
        sc = ttk.Frame(f)
        sc.grid(row=2, column=1, sticky="w")
        ttk.Radiobutton(sc, text="strong (n fix)", variable=self.scaling, value="strong").pack(side="left")
        ttk.Radiobutton(sc, text="weak (n = baza x thread-uri)", variable=self.scaling, value="weak").pack(
            side="left", padx=10)
        ttk.Label(f, text="Rulari / warm-up").grid(row=3, column=0, sticky="w", padx=6, pady=3)
        rw = ttk.Frame(f)
        rw.grid(row=3, column=1, sticky="w")
        ttk.Entry(rw, textvariable=self.runs, width=6).pack(side="left")
        ttk.Label(rw, text="  /  ").pack(side="left")
        ttk.Entry(rw, textvariable=self.warmup, width=6).pack(side="left")

        # 3) thread-uri
        f = ttk.LabelFrame(main, text="Thread-uri")
        f.grid(row=2, column=0, sticky="ew", **pad)
        phys_txt = str(self.physical) if self.physical else "necunoscut"
        ttk.Label(f, text=f"Masina: {self.logical} thread-uri logice, nuclee fizice: {phys_txt}").grid(
            row=0, column=0, columnspan=10, sticky="w", padx=6, pady=(4, 2))
        grid = ttk.Frame(f)
        grid.grid(row=1, column=0, sticky="w", padx=6)
        for i, v in enumerate(thread_presets(self.logical, self.physical)):
            var = tk.BooleanVar(value=True)
            var.trace_add("write", lambda *_: self._on_change())
            self.thread_vars[v] = var
            ttk.Checkbutton(grid, text=str(v), variable=var).grid(row=i // 10, column=i % 10, padx=4, sticky="w")
        row = ttk.Frame(f)
        row.grid(row=2, column=0, sticky="w", padx=6, pady=(2, 6))
        ttk.Button(row, text="Toate", width=8, command=lambda: self._set_all_threads(True)).pack(side="left")
        ttk.Button(row, text="Niciunul", width=8, command=lambda: self._set_all_threads(False)).pack(
            side="left", padx=4)
        ttk.Label(row, text="   Alte valori (ex: 3,6,24):").pack(side="left")
        ttk.Entry(row, textvariable=self.custom_threads, width=18).pack(side="left", padx=4)

        # 4) avansat
        f = ttk.LabelFrame(main, text="Avansat")
        f.grid(row=3, column=0, sticky="ew", **pad)
        f.columnconfigure(1, weight=1)
        f.columnconfigure(3, weight=1)
        ttk.Label(f, text="Nuclee fizice").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(f, textvariable=self.phys, width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(f, text="Nume CPU").grid(row=0, column=2, sticky="w", padx=6)
        ttk.Entry(f, textvariable=self.cpu).grid(row=0, column=3, sticky="ew", padx=(0, 6))
        ttk.Label(f, text="OMP_PROC_BIND").grid(row=1, column=0, sticky="w", padx=6, pady=3)
        ttk.Combobox(f, textvariable=self.bind_var, state="readonly", width=12,
                     values=["(implicit)", "false", "true", "close", "spread", "master"]).grid(
            row=1, column=1, sticky="w")
        ttk.Label(f, text="OMP_PLACES").grid(row=1, column=2, sticky="w", padx=6)
        ttk.Combobox(f, textvariable=self.places_var, state="readonly", width=12,
                     values=["(implicit)", "cores", "threads", "sockets"]).grid(row=1, column=3, sticky="w")
        ttk.Label(f, text="Memorie max (MB)").grid(row=2, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(f, textvariable=self.max_mem, width=8).grid(row=2, column=1, sticky="w")
        ttk.Label(f, text="Nota").grid(row=2, column=2, sticky="w", padx=6)
        ttk.Entry(f, textvariable=self.note).grid(row=2, column=3, sticky="ew", padx=(0, 6))
        ttk.Label(f, text="Fisier CSV").grid(row=3, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(f, textvariable=self.out).grid(row=3, column=1, columnspan=2, sticky="ew", padx=(0, 6))
        ttk.Checkbutton(f, text="nume automat", variable=self.auto_out).grid(row=3, column=3, sticky="w")

        # 5) comanda + avertismente + butoane
        f = ttk.Frame(main)
        f.grid(row=4, column=0, sticky="ew", **pad)
        f.columnconfigure(0, weight=1)
        self.preview = ttk.Label(f, text="", wraplength=780, justify="left", font=("TkFixedFont", 9))
        self.preview.grid(row=0, column=0, columnspan=6, sticky="w")
        self.warn = ttk.Label(f, text="", wraplength=780, justify="left", foreground="#b45309")
        self.warn.grid(row=1, column=0, columnspan=6, sticky="w", pady=(2, 4))
        self.run_btn = ttk.Button(f, text="Ruleaza", command=self._run)
        self.run_btn.grid(row=2, column=0, sticky="w")
        self.stop_btn = ttk.Button(f, text="Opreste", command=self._stop, state="disabled")
        self.stop_btn.grid(row=2, column=1, padx=4)
        ttk.Button(f, text="Copiaza comanda", command=self._copy_cmd).grid(row=2, column=2, padx=4)
        self.plot_btn = ttk.Button(f, text="Genereaza grafice", command=self._plots, state="disabled")
        self.plot_btn.grid(row=2, column=3, padx=4)
        ttk.Button(f, text="Deschide results/", command=self._open_results).grid(row=2, column=4, padx=4)

        # 6) output
        f = ttk.LabelFrame(main, text="Output")
        f.grid(row=5, column=0, sticky="nsew", **pad)
        f.rowconfigure(0, weight=1)
        f.columnconfigure(0, weight=1)
        self.text = tk.Text(f, height=14, wrap="none", font=("TkFixedFont", 9), state="disabled")
        self.text.grid(row=0, column=0, sticky="nsew")
        sy = ttk.Scrollbar(f, orient="vertical", command=self.text.yview)
        sy.grid(row=0, column=1, sticky="ns")
        sx = ttk.Scrollbar(f, orient="horizontal", command=self.text.xview)
        sx.grid(row=1, column=0, sticky="ew")
        self.text.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)

    # ------------------------------------------------------------ logica de comanda
    def _set_all_threads(self, value):
        for v in self.thread_vars.values():
            v.set(value)

    def _selected_threads(self):
        vals = {v for v, var in self.thread_vars.items() if var.get()}
        vals.update(parse_number_list(self.custom_threads.get(), "Thread-uri"))
        if not vals:
            raise ValueError("Alege cel putin o valoare pentru numarul de thread-uri.")
        return sorted(vals)

    def _int_field(self, var, what, minimum):
        try:
            v = int(var.get().strip())
        except ValueError:
            raise ValueError(f"{what}: trebuie sa fie un numar intreg")
        if v < minimum:
            raise ValueError(f"{what}: minim {minimum}")
        return v

    def _out_path(self):
        if self.auto_out.get():
            return f"results/{self.algo.get()}_{self.scaling.get()}.csv"
        return self.out.get().strip()

    def build_command(self):
        """Intoarce (cmd, env, avertismente). Ridica ValueError cu un mesaj clar daca ceva e invalid."""
        exe = self.exe.get().strip()
        if not exe:
            raise ValueError("Alege executabilul bench.")
        sizes = parse_number_list(self.sizes.get(), "Dimensiuni")
        if not sizes:
            raise ValueError("Introdu cel putin o dimensiune (ex: 1e6,1e7).")
        threads = self._selected_threads()
        runs = self._int_field(self.runs, "Rulari", 1)
        warmup = self._int_field(self.warmup, "Warm-up", 0)
        phys = self._int_field(self.phys, "Nuclee fizice", 0)
        max_mem = self._int_field(self.max_mem, "Memorie max", 1)
        out = self._out_path()
        if not out:
            raise ValueError("Alege un fisier CSV de iesire.")

        cmd = [exe, "--algo", self.algo.get(), "--sizes", ",".join(str(s) for s in sizes),
               "--threads", ",".join(str(t) for t in threads), "--scaling", self.scaling.get(),
               "--runs", str(runs), "--warmup", str(warmup), "--out", out, "--max-mem-mb", str(max_mem)]
        if phys > 0:
            cmd += ["--physical-cores", str(phys)]
        if self.cpu.get().strip():
            cmd += ["--cpu", self.cpu.get().strip()]
        if self.note.get().strip():
            cmd += ["--note", self.note.get().strip()]

        env = os.environ.copy()
        if self.bind_var.get() != "(implicit)":
            env["OMP_PROC_BIND"] = self.bind_var.get()
        if self.places_var.get() != "(implicit)":
            env["OMP_PLACES"] = self.places_var.get()

        warnings = []
        if "cmake-build-debug" in exe.replace("\\", "/"):
            warnings.append("Executabilul pare din build Debug: rezultatele nu sunt valide. Foloseste Release.")
        if max(threads) > self.logical:
            warnings.append(f"Ai ales {max(threads)} thread-uri, mai mult decat cele {self.logical} logice ale masinii.")
        elif phys and max(threads) > phys:
            warnings.append(f"Peste {phys} thread-uri se folosesc nuclee logice (hyper-threading): "
                            "scalarea nu mai e liniara.")
        top = max(sizes) * (max(threads) if self.scaling.get() == "weak" else 1)
        est_gb = top * MEM_BYTES[self.algo.get()] / 1e9
        if est_gb >= 1.5:
            warnings.append(f"Memorie estimata pentru cea mai mare configuratie: ~{est_gb:.1f} GB.")
        return cmd, env, warnings

    def _fmt_cmd(self, cmd):
        return subprocess.list2cmdline(cmd) if IS_WIN else shlex.join(cmd)

    def _on_change(self):
        if self.auto_out.get():
            new_out = self._out_path()
            if self.out.get() != new_out:  # fara set inutil: orice set declanseaza din nou trace-ul
                self.out.set(new_out)
        try:
            cmd, env, warnings = self.build_command()
            extra = []
            if "OMP_PROC_BIND" in env and env.get("OMP_PROC_BIND") != os.environ.get("OMP_PROC_BIND"):
                extra.append(f"OMP_PROC_BIND={env['OMP_PROC_BIND']}")
            if "OMP_PLACES" in env and env.get("OMP_PLACES") != os.environ.get("OMP_PLACES"):
                extra.append(f"OMP_PLACES={env['OMP_PLACES']}")
            env_txt = ("[" + " ".join(extra) + "] ") if extra else ""
            self.preview.configure(text=env_txt + self._fmt_cmd(cmd), foreground="")
            self.warn.configure(text="\n".join(warnings))
            self._valid = True
        except ValueError as e:
            self.preview.configure(text=str(e), foreground="#b91c1c")
            self.warn.configure(text="")
            self._valid = False
        self._refresh_buttons()

    def _refresh_buttons(self):
        self.run_btn.configure(state="normal" if (getattr(self, "_valid", False) and not self._busy) else "disabled")
        self.stop_btn.configure(state="normal" if self._busy else "disabled")

    # ------------------------------------------------------------ actiuni
    def _browse_exe(self):
        p = filedialog.askopenfilename(title="Alege bench", initialdir=str(ROOT))
        if p:
            self.exe.set(p)

    def _copy_cmd(self):
        try:
            cmd, _, _ = self.build_command()
        except ValueError as e:
            messagebox.showerror("Comanda invalida", str(e))
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._fmt_cmd(cmd))

    def _append(self, s):
        self.text.configure(state="normal")
        self.text.insert("end", s)
        self.text.see("end")
        self.text.configure(state="disabled")

    def _run(self):
        try:
            cmd, env, _ = self.build_command()
        except ValueError as e:
            messagebox.showerror("Comanda invalida", str(e))
            return
        if not Path(cmd[0]).exists():
            messagebox.showerror("Executabil lipsa",
                                 f"Nu exista: {cmd[0]}\nCompileaza proiectul (profil Release) sau alege fisierul manual.")
            return
        out_path = Path(cmd[cmd.index("--out") + 1])
        out_abs = out_path if out_path.is_absolute() else ROOT / out_path
        try:
            out_abs.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            messagebox.showerror("Nu pot crea folderul", str(e))
            return
        self.last_csv = out_abs
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self._append("$ " + self._fmt_cmd(cmd) + "\n\n")
        self._busy = True
        self.plot_btn.configure(state="disabled")
        self._refresh_buttons()
        threading.Thread(target=self._worker, args=(cmd, env), daemon=True).start()

    def _worker(self, cmd, env):
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                         errors="replace", bufsize=1, creationflags=NO_WINDOW)
            for line in self.proc.stdout:
                self.q.put(("line", line))
            self.q.put(("done", self.proc.wait()))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", str(e)))

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._append("\n[oprit de utilizator]\n")

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "line":
                    self._append(payload)
                elif kind == "plot":
                    self._append(payload)
                elif kind == "done":
                    self._busy = False
                    ok = payload == 0 and self.last_csv and self.last_csv.exists()
                    self._append(f"\n[terminat, cod {payload}]\n")
                    self.plot_btn.configure(state="normal" if ok else "disabled")
                    self._refresh_buttons()
                elif kind == "error":
                    self._busy = False
                    self._append(f"\n[eroare la pornire: {payload}]\n")
                    self._refresh_buttons()
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _plots(self):
        script = ROOT / "scripts" / "plot.py"
        if not script.exists():
            messagebox.showerror("Lipseste scriptul", f"Nu gasesc {script}")
            return
        if not self.last_csv or not self.last_csv.exists():
            messagebox.showerror("Lipseste CSV-ul", "Ruleaza mai intai benchmark-ul.")
            return

        def work():
            try:
                r = subprocess.run([sys.executable, str(script), str(self.last_csv)], cwd=str(ROOT),
                                   capture_output=True, text=True, creationflags=NO_WINDOW, timeout=300)
                self.q.put(("plot", "\n" + (r.stdout or "") + (r.stderr or "") +
                            ("[grafice generate in results/plots/]\n" if r.returncode == 0 else
                             "[plot.py a esuat: ai instalat matplotlib? pip install matplotlib]\n")))
            except Exception as e:  # noqa: BLE001
                self.q.put(("plot", f"\n[eroare la grafice: {e}]\n"))

        threading.Thread(target=work, daemon=True).start()

    def _open_results(self):
        target = ROOT / "results" / "plots"
        if not target.exists():
            target = ROOT / "results"
        target.mkdir(parents=True, exist_ok=True)
        try:
            open_path(target)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Nu pot deschide folderul", str(e))

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()