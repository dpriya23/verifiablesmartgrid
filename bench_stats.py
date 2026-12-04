#!/usr/bin/env python3
"""Statistically rigorous performance evaluation (reviewer comment 3).

What it produces (all under --outdir):
  env.json                     hardware / software / seeds / protocol of the experiment (CPU-only statement included)
  table2_primitives.{md,tex,csv}   every primitive: n, mean +- SD, 95% CI, median, IQR, min, max, CV, outliers
  table3_costs.{md,tex,csv}        per-role cost of every scheme (mean +- SD, 95% CI)
  table_tests.{md,tex,csv}         paired t-test + Wilcoxon signed-rank (Holm-corrected), effect sizes with bootstrap CIs
  fig2_sm / fig3_an / fig4_cc  .{png,pdf}   figures WITH error bars
  raw_primitives.csv, raw_composites.csv    every individual timing sample (so reviewers can re-analyse)

Design (what makes the comparison fair and the statistics valid)
  * Per-primitive samples: n = --iters timings after --warmup runs, inputs drawn from a seeded pool, GC disabled,
    time.perf_counter_ns.  Fast primitives are timed in back-to-back batches (reps) and divided; reps is reported.
  * Scheme costs are measured as COMPOSITES that execute each scheme's operation sequence (paper Sec. 8.1 counts).
    All schemes are timed in the same iteration, in randomised order, on the same pool index -> paired samples that
    cancel drift (thermal, frequency scaling, background load).
  * Tests: paired t-test and Wilcoxon signed-rank on the per-iteration differences, Holm correction across all
    comparisons, plus effect sizes (reduction %, speed-up, Cohen's d_z) with paired-bootstrap 95% CIs.
    With large n the p-values are tiny; the effect sizes and their CIs carry the information.
  * Timing noise is not controlled by seeds; seeds fix the inputs, the interleaving order and the bootstrap.

Revision 2 (reviewer follow-up)
  * Ming et al. [18] and Zuo et al. [5] are now timed in the same paired composites (Zuo, and Ming's control-center step,
    are LOWER BOUNDS: map-to-point hashing / discrete-log steps are not timed; marked ">=" everywhere).
  * Modular exponentiation is timed per scheme with that scheme's own parameters (EEFDA: N^2 of 2048 bits; DUDA: N^2 of
    4096 bits; MD-EDA: 1024-bit modulus -- the ciphertext sizes used in the communication analysis).  Options below.
  * Pairing time: use --tbp-samples (see measure_pairing.py).  If no samples are given the 4.21 ms literature value is used
    as a constant, every result that depends on it is marked "[assumed Tbp]", and table_tbp_sensitivity shows how the
    conclusions change with Tbp (break-even values).
  * Fig. 3 uses a logarithmic y axis (--an-scale) and a second, linear zoom figure without the pairing-based schemes.
  * measured_numbers.tex (LaTeX macros) and suggested_text.md (abstract / Sec. 8 / conclusion sentences) are generated from
    the measurements, so the manuscript can be updated without retyping numbers.
  * All text files are written as UTF-8 (the earlier version wrote the +- sign in the console code page on Windows).

Usage
  python bench_stats.py --iters 1000 --warmup 100 --seed 12345 --plot --outdir results
  python bench_stats.py --tbp-samples my_pairing_ms.csv     # your own measured pairing times (one value in ms per line)
  python bench_stats.py --pin 2 --backend coincurve         # pin to CPU 2, use the C ECC library
"""
import argparse, csv, gc, hashlib, json, math, os, platform, random, statistics, subprocess, sys, time
from importlib import metadata

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ecc import G, N as Q                                    # noqa: E402  (pure-python fallback backend, group order)

PC = time.perf_counter_ns
POOL = 256
MASK = POOL - 1
SCHEMES = ("Proposed", "MD-EDA", "EEFDA", "DUDA", "Ming", "Zuo")
BASELINES = SCHEMES[1:]
ROLES = ("SM", "AN", "CC")
KEY = {"Proposed": "Prop", "MD-EDA": "MDEDA", "EEFDA": "EEFDA", "DUDA": "DUDA", "Ming": "Ming", "Zuo": "Zuo"}
# lower bounds: operations that cannot be timed with the primitives of Table 2 are left out of these entries
LOWER = {("Zuo", "SM"), ("Zuo", "AN"), ("Zuo", "CC"), ("Ming", "CC")}
# cost components that are pairings: number of pairings per (scheme, role) is returned by pairings_in()
PAIRING_USERS = {("MD-EDA", "AN"), ("MD-EDA", "CC"), ("Zuo", "AN"), ("Zuo", "CC")}


def pairings_in(scheme, role, na):
    """Number of pairings in one 'unit' of the role (AN: one active meter; CC: the whole aggregate check)."""
    return {("MD-EDA", "AN"): 1, ("MD-EDA", "CC"): 2, ("Zuo", "AN"): 1, ("Zuo", "CC"): 2 * (na + 1)}.get((scheme, role), 0)


def label(scheme, role, pairing_measured=True):
    s = scheme
    if (scheme, role) in LOWER:
        s += " (>=)"
    if not pairing_measured and (scheme, role) in PAIRING_USERS:
        s += " [assumed Tbp]"
    return s


# --------------------------------------------------------------------------------------------- environment
def _run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except Exception:
        return ""


def cpu_model():
    if sys.platform.startswith("win"):
        out = _run('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"')
        if out:
            return out.splitlines()[0].strip()
    elif sys.platform == "darwin":
        out = _run("sysctl -n machdep.cpu.brand_string")
        if out:
            return out
    else:
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def capture_env(args, backend_name, backend_ver, pairing_note, pairing_measured=False):
    ram = None
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    libs = {}
    for name in ("numpy", "scipy", "matplotlib", "coincurve", "gmpy2", "cryptography", "psutil"):
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libs[name] = None
    return {
        "cpu": cpu_model(), "logical_cores": os.cpu_count(), "ram_gib": ram,
        "os": platform.platform(), "python": sys.version.split()[0], "libraries": libs,
        "ecc_backend": backend_name, "ecc_backend_version": backend_ver,
        "gpu": "none: all cryptographic operations run on the CPU (single thread); no GPU or hardware accelerator is used",
        "pairing_source": pairing_note, "pairing_measured": pairing_measured,
        "modexp_parameters": {
            "Texp (EEFDA, Zuo lower bound)": f"modulus N^2 = {2 * args.paillier_bits} bits, exponent {args.paillier_bits} bits",
            "TexpDUDA": f"modulus N^2 = {2 * args.duda_n_bits} bits, exponent {args.duda_n_bits} bits",
            "TexpMDEDA": f"modulus {args.mdeda_mod_bits} bits, exponent {args.mdeda_mod_bits} bits (assumption: ciphertext size 1024 bits)"},
        "timer": "time.perf_counter_ns", "gc_disabled_during_timing": True,
        "iterations": args.iters, "warmup": args.warmup, "seed": args.seed,
        "cpu_pinned_to": args.pin, "bootstrap_resamples": args.boot,
        "note": "Seeds fix inputs, interleaving order and bootstrap; wall-clock noise is not seeded.",
    }


# --------------------------------------------------------------------------------------------- primitives
def build_backend(kind, scalars):
    sb = [s.to_bytes(32, "big") for s in scalars]
    if kind in ("auto", "coincurve"):
        try:
            from coincurve import PrivateKey, PublicKey
            pts = [PrivateKey(b).public_key for b in sb]
            mul = lambda j: pts[j].multiply(sb[(j + 7) & MASK])
            add = lambda j: PublicKey.combine_keys([pts[j], pts[(j + 1) & MASK]])
            return "coincurve (libsecp256k1)", metadata.version("coincurve"), mul, add
        except ImportError:
            if kind == "coincurve":
                raise SystemExit("coincurve requested but not installed (pip install coincurve)")
    pts = [s * G for s in scalars]
    mul = lambda j: pts[j] * scalars[(j + 7) & MASK]
    add = lambda j: pts[j] + pts[(j + 1) & MASK]
    return "pure-python (ecc.py)  [absolute timings NOT comparable with C libraries]", "n/a", mul, add


def make_powmod(rng, mod_bits, exp_bits):
    """x^e mod m with random odd m of mod_bits bits and e of exp_bits bits (gmpy2 if available)."""
    mod = rng.getrandbits(mod_bits) | (1 << (mod_bits - 1)) | 1
    exps = [rng.getrandbits(exp_bits) | (1 << (exp_bits - 1)) for _ in range(POOL)]
    bases = [rng.randrange(2, mod) for _ in range(POOL)]
    try:
        import gmpy2
        mod_m, bases_m, exps_m = gmpy2.mpz(mod), [gmpy2.mpz(b) for b in bases], [gmpy2.mpz(e) for e in exps]
        return lambda j: gmpy2.powmod(bases_m[j], exps_m[j], mod_m)
    except ImportError:
        return lambda j: pow(bases[j], exps[j], mod)


def build_primitives(args, rng):
    scalars = [rng.randrange(1, Q) for _ in range(POOL)]
    bname, bver, mul, add = build_backend(args.backend, scalars)
    msgs = [rng.randbytes(64) for _ in range(POOL)]
    texp = make_powmod(rng, 2 * args.paillier_bits, args.paillier_bits)          # EEFDA (Paillier, N^2 = 2048 bits)
    texp_d = make_powmod(rng, 2 * args.duda_n_bits, args.duda_n_bits)            # DUDA (N^2 = 4096 bits)
    texp_m = make_powmod(rng, args.mdeda_mod_bits, args.mdeda_mod_bits)          # MD-EDA (1024-bit ciphertext)
    a = [rng.randrange(Q) for _ in range(POOL)]
    b = [rng.randrange(Q) for _ in range(POOL)]
    prims = {"Tpm": mul, "Tpa": add, "Texp": texp, "TexpDUDA": texp_d, "TexpMDEDA": texp_m,
             "Th": lambda j: hashlib.sha256(msgs[j]).digest(),
             "Ta": lambda j: (a[j] + b[j]) % Q,
             "Tm": lambda j: (a[j] * b[j]) % Q}
    return prims, bname, bver


def time_single(fn, iters, warmup):
    t = []
    for j in range(30):
        t0 = PC(); fn(j); t.append(PC() - t0)
    est = max(statistics.median(t), 1)
    reps = int(min(max(1, 200_000 // est), 4000))                  # aim for >= ~0.2 ms per sample
    for i in range(warmup):
        for r in range(reps):
            fn((i * reps + r) & MASK)
    out = np.empty(iters)
    gc.disable()
    try:
        for i in range(iters):
            base = i * reps
            t0 = PC()
            for r in range(reps):
                fn((base + r) & MASK)
            out[i] = (PC() - t0) / reps / 1e6
    finally:
        gc.enable()
    return out, reps


# --------------------------------------------------------------------------------------------- operation counts
def seq(scheme, role, D, na=1000):
    """Operation sequences exactly as in Section 8.1 (AN = per active meter; CC = one aggregate check).
    Ming and Zuo follow the operation counts of the comparison table (lower bounds where marked in LOWER)."""
    S = {
        ("Proposed", "SM"): [("Tpm", 3), ("Tpa", 1), ("Th", 2), ("Ta", D), ("Tm", D - 1)],
        ("MD-EDA", "SM"): [("TexpMDEDA", 1), ("Tpm", 1), ("Th", 1)],
        ("EEFDA", "SM"): [("Texp", 2), ("Th", 2)],
        ("DUDA", "SM"): [("TexpDUDA", 2), ("Tpm", 1), ("Th", 1)],
        ("Ming", "SM"): [("Tpm", 4)],
        ("Zuo", "SM"): [("Texp", 4), ("Tm", D)],
        ("Proposed", "AN"): [("Tpm", 2), ("Tpa", 1), ("Th", 1), ("Ta", 1)],
        ("MD-EDA", "AN"): [("Tbp", 1), ("Th", 1), ("Ta", 1)],
        ("EEFDA", "AN"): [("Th", 1), ("Ta", 1)],
        ("DUDA", "AN"): [("Tpm", 2), ("Th", 1), ("Ta", 1)],
        ("Ming", "AN"): [("Tpm", 2)],
        ("Zuo", "AN"): [("Tbp", 1), ("Tm", 4)],
        ("Proposed", "CC"): [("Tpm", 2), ("Tpa", 1), ("Ta", D)],
        ("MD-EDA", "CC"): [("Tbp", 2), ("TexpMDEDA", 1), ("Th", 1)],
        ("EEFDA", "CC"): [("Texp", 2), ("Th", 1)],
        ("DUDA", "CC"): [("TexpDUDA", 2), ("Tpm", 2), ("Th", 1)],
        ("Ming", "CC"): [("Tpm", 4)],
        ("Zuo", "CC"): [("Tbp", 2 * (na + 1))],
    }
    return S[(scheme, role)]


def compile_seq(sq, prims):
    fns = [(prims[n], c) for n, c in sq if n != "Tbp" and c > 0]
    tbp = sum(c for n, c in sq if n == "Tbp")
    return fns, tbp


def run_composites(compiled, iters, warmup, rng, tbp_samples):
    """compiled: name -> (fns, n_tbp).  All names are timed in every iteration, in random order."""
    names = list(compiled)
    out = {n: np.empty(iters) for n in names}
    gc.disable()
    try:
        for i in range(-warmup, iters):
            order = names[:]
            rng.shuffle(order)
            for n in order:
                fns, tb = compiled[n]
                t0 = PC()
                for fn, c in fns:
                    for k in range(c):
                        fn((i * 13 + k) & MASK)
                dt = (PC() - t0) / 1e6
                if i >= 0:
                    out[n][i] = dt + tb * tbp_samples[i % len(tbp_samples)]
    finally:
        gc.enable()
    return out


# --------------------------------------------------------------------------------------------- statistics
def summarize(x):
    x = np.asarray(x, float)
    n = len(x)
    mean, sd = x.mean(), x.std(ddof=1) if n > 1 else 0.0
    sem = sd / math.sqrt(n)
    tc = sps.t.ppf(0.975, n - 1) if n > 1 else 0.0
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    return dict(n=n, mean=mean, sd=sd, sem=sem, ci_lo=mean - tc * sem, ci_hi=mean + tc * sem, median=med,
                q1=q1, q3=q3, iqr=iqr, min=x.min(), max=x.max(), cv=100 * sd / mean if mean else float("nan"),
                outliers=out)


def fmt(v, sd=None):
    if sd is not None and sd > 1e-9 * max(abs(v), 1e-12):
        dec = min(max(1 - int(math.floor(math.log10(sd))), 0), 6)
        return f"{v:.{dec}f} ± {sd:.{dec}f}"
    return f"{v:.4g}" + (" ± 0" if sd == 0 else "")


def tex(s):
    return (s.replace("±", r"$\pm$").replace(">=", r"$\geq$").replace("[assumed Tbp]", r"$^{\dagger}$").replace("_", r"\_").replace("%", r"\%")
             .replace("<", r"$<$").replace(">", r"$>$"))


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return "<1e-300" if p == 0 else f"{p:.2e}"


def pct(v, lo, hi):
    """Percent reduction of the proposed scheme (positive = proposed faster); readable even for huge slowdowns."""
    f = (lambda x: f"{x:+.1f}") if abs(v) < 1000 else (lambda x: f"{x:+.3g}")
    return f"{f(v)}% [{f(lo)}, {f(hi)}]"


def ratio_txt(r, lo, hi):
    """baseline / proposed; below 1 means the proposed scheme is slower (reported explicitly)."""
    s = f"{r:.3g}x [{lo:.3g}, {hi:.3g}]"
    return s if r >= 1 else s + f" (proposed {1 / r:.3g}x slower)"


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def compare(base, prop, rng, boot):
    """Paired comparison of per-iteration costs (ms).  Positive reduction = proposed is faster."""
    d = base - prop
    t = sps.ttest_rel(base, prop)
    try:
        w = sps.wilcoxon(d).pvalue
    except ValueError:
        w = float("nan")
    n = len(d)
    red, ratio = [], []
    for _ in range(boot // 500):
        idx = rng.integers(0, n, size=(500, n))
        mb, mp = base[idx].mean(1), prop[idx].mean(1)
        red.append(1 - mp / mb); ratio.append(mb / mp)
    red, ratio = np.concatenate(red), np.concatenate(ratio)
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("inf")
    return dict(reduction=100 * (1 - prop.mean() / base.mean()),
                red_lo=100 * np.percentile(red, 2.5), red_hi=100 * np.percentile(red, 97.5),
                speedup=base.mean() / prop.mean(), sp_lo=np.percentile(ratio, 2.5), sp_hi=np.percentile(ratio, 97.5),
                dz=dz, p_t=float(t.pvalue), p_w=float(w), mean_diff=d.mean())


# --------------------------------------------------------------------------------------------- output helpers
def write_table(path_base, header, rows):
    with open(path_base + ".csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(path_base + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    tx = [r"\begin{tabular}{" + "l" * 2 + "r" * (len(header) - 2) + "}", r"\toprule",
          " & ".join(tex(h) for h in header) + r" \\", r"\midrule"]
    tx += [" & ".join(tex(str(c)) for c in r) + r" \\" for r in rows]
    tx += [r"\bottomrule", r"\end{tabular}"]
    open(path_base + ".tex", "w", encoding="utf-8").write("\n".join(tx) + "\n")


def plot_all(outdir, D_list, sm_prop_by_D, cc_prop_by_D, head, an_unit, na_list, errmode, an_scale="log"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"Proposed": "tab:blue", "MD-EDA": "tab:red", "EEFDA": "tab:green", "DUDA": "tab:orange",
           "Ming": "tab:purple", "Zuo": "tab:brown"}
    mk = {"Proposed": "o", "MD-EDA": "s", "EEFDA": "x", "DUDA": "^", "Ming": "d", "Zuo": "v"}
    plt.rcParams.update({"font.size": 9})

    def err(x):                                                    # error bar half-width
        s = summarize(x)
        return s["sd"] if errmode == "sd" else (s["ci_hi"] - s["ci_lo"]) / 2

    label_ = "±1 SD" if errmode == "sd" else "95% CI of the mean"

    def draw(fname, title, prop_by_D, role, skip=()):
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        ax.errorbar(D_list, [np.mean(prop_by_D[d]) for d in D_list], yerr=[err(prop_by_D[d]) for d in D_list],
                    color=col["Proposed"], marker=mk["Proposed"], ms=4, capsize=3, lw=1.3, label="Proposed")
        for b in BASELINES:
            if b in skip:
                continue
            x = head[(b, role)]
            m, e = np.mean(x), err(x)
            ax.plot(D_list, [m] * len(D_list), color=col[b], marker=mk[b], ms=4, lw=1.1, label=label_name(b, role))
            ax.fill_between(D_list, m - e, m + e, color=col[b], alpha=0.18)
        ax.set_xlabel("Data dimensions (D)"); ax.set_ylabel("Execution time (ms)")
        ax.set_title(f"{title} (error bars: {label_})", fontsize=9)
        ax.grid(alpha=.3); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"{fname}.{ext}"), dpi=300)
        plt.close(fig)

    def label_name(b, role):
        return b + (" (>=)" if (b, role) in LOWER else "")

    draw("fig2_sm", "Computation cost at smart meter", sm_prop_by_D, "SM")
    # Zuo's control-centre cost grows with n_a (2(n_a+1) pairings) and is not drawn on the D axis; it is in table3_costs
    draw("fig4_cc", "Computation cost at control center", cc_prop_by_D, "CC", skip=("Zuo",))

    def an_fig(fname, schemes, scale, title):
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        for s_ in schemes:
            x = an_unit[s_]
            mu, sd = np.mean(x), np.std(x, ddof=1)
            # n_a independent per-meter costs: the mean scales with n_a, the SD with sqrt(n_a)
            e = [sd * math.sqrt(n) if errmode == "sd" else sps.t.ppf(0.975, len(x) - 1) * sd / math.sqrt(len(x)) * n
                 for n in na_list]
            y = [mu * n for n in na_list]
            e = [min(a, 0.9 * b) for a, b in zip(e, y)]                # keep error bars positive on a log axis
            ax.errorbar(na_list, y, yerr=e, color=col[s_], marker=mk[s_], ms=4, capsize=3, lw=1.2, label=label_name(s_, "AN"))
        ax.set_yscale(scale)
        ax.set_xlabel("Number of smart meters (n_a)"); ax.set_ylabel("Execution time (ms)")
        ax.set_title(f"{title} (error bars: {label_})", fontsize=9)
        ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"{fname}.{ext}"), dpi=300)
        plt.close(fig)

    an_fig("fig3_an", SCHEMES, an_scale, f"Computation cost at aggregator node ({an_scale} scale)")
    an_fig("fig3b_an_zoom", [s_ for s_ in SCHEMES if (s_, "AN") not in PAIRING_USERS], "linear",
           "Aggregator node without pairing-based schemes")


def tbp_sensitivity(outdir, head, raw_prim, n_big, tbp_mean, measured):
    """How do the conclusions depend on the pairing time?  Break-even Tbp and cost ratios for a grid of Tbp values."""
    grid = [0.5, 1.0, 2.0, 4.21, 8.0]
    rows = []
    for role in ("AN", "CC"):
        prop = head[("Proposed", role)].mean()
        for b in ("MD-EDA", "Zuo"):
            k = pairings_in(b, role, n_big)
            nonpair = head[(b, role)].mean() - k * tbp_mean       # everything except the pairings (incl. harness overhead)
            be = (prop - nonpair) / k
            be_txt = f"{be:.4g}" if be > 0 else "none (baseline slower even if Tbp = 0)"
            rows.append([role, label(b, role), be_txt] + [f"{(nonpair + k * t) / prop:.3g}x" for t in grid])
    rows.append(["SM", "MD-EDA", "not applicable (no pairing at the meter)"] + ["-"] * len(grid))
    hdr = ["Role", "Baseline", "break-even Tbp (ms): baseline faster below it"] + [f"baseline/proposed cost at Tbp={t:g} ms" for t in grid]
    write_table(os.path.join(outdir, "table_tbp_sensitivity"), hdr, rows)
    return rows


def phrase(base_mean, prop_mean):
    """'N% lower than ...' / 'N% higher than ...' for the proposed scheme relative to a baseline."""
    r = 100 * (1 - prop_mean / base_mean)
    if abs(r) < 1.0:
        return "about the same as", r
    return (f"{r:.0f}% lower than", r) if r >= 0 else (f"{-r:.0f}% higher than", r)


def write_manuscript_outputs(outdir, head, n_big, env, pairing_measured, tests):
    """measured_numbers.tex (macros) and suggested_text.md (sentences for abstract / Section 8 / conclusion)."""
    M = {}
    def mean_sd(x):
        return float(np.mean(x)), float(np.std(x, ddof=1))
    def f3(v):
        return f"{v:.3g}" if v >= 0.01 else f"{v:.2g}"
    for role in ROLES:
        for sc in SCHEMES:
            mu, sd = mean_sd(head[(sc, role)])
            M[f"m{role}{KEY[sc]}Mean"], M[f"m{role}{KEY[sc]}SD"] = f3(mu), f3(sd)
            M[f"m{role}{KEY[sc]}MS"] = f"{f3(mu)} $\\pm$ {f3(sd)}"
        pm = head[("Proposed", role)].mean()
        for b in BASELINES:
            bm = head[(b, role)].mean()
            M[f"mRed{role}{KEY[b]}"] = f"{100 * (1 - pm / bm):.0f}"
            M[f"mSpeed{role}{KEY[b]}"] = f"{bm / pm:.3g}"
    for sc in SCHEMES:
        mu, sd = mean_sd(head[(sc, "AN")])
        M[f"mANBatch{KEY[sc]}"] = f"{mu * n_big:.1f}"
        M[f"mANBatchSD{KEY[sc]}"] = f"{sd * math.sqrt(n_big):.1f}"
    M["mnA"] = str(n_big)
    with open(os.path.join(outdir, "measured_numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by bench_stats.py from the measurements -- do not edit\n")
        for k, v in sorted(M.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    sm = {b: head[(b, "SM")].mean() for b in SCHEMES}
    cc = {b: head[(b, "CC")].mean() for b in SCHEMES}
    an = {b: head[(b, "AN")].mean() * n_big for b in SCHEMES}
    pr = sm["Proposed"]
    L = []
    L.append("# Suggested manuscript updates (generated from the measurements; check every number before use)\n")
    L.append(f"Platform: {env['cpu']}, {env['ram_gib']} GiB RAM, {env['os']}, Python {env['python']}, "
             f"ECC backend {env['ecc_backend']}; CPU only.\n")
    if not pairing_measured:
        L.append("**Pairing time was not measured** (constant 4.21 ms literature value). Results marked [assumed Tbp] depend on it; "
                 "see table_tbp_sensitivity.\n")
    p1, _ = phrase(sm["EEFDA"], pr); p2, _ = phrase(sm["DUDA"], pr); p3, r3 = phrase(sm["Ming"], pr)
    beaten_sm = [b_ for b_ in BASELINES if sm[b_] < pr]
    beaten_cc = [b_ for b_ in BASELINES if cc[b_] < cc["Proposed"]]
    if not beaten_sm and not beaten_cc:
        lead = "has the lowest computation cost at the smart meter and at the control center of the compared schemes"
    else:
        lead = ("is cheaper than most compared schemes at the smart meter and the control center"
                + (f" (exceptions at the meter: {', '.join(beaten_sm)}" if beaten_sm else " (")
                + (f"{'; ' if beaten_sm else 'exceptions at the control center: '}" + (', '.join(beaten_cc) if beaten_cc else "")
                   if beaten_cc else "") + ")")
    L.append("## Abstract (replace the sentence on performance)\n")
    L.append(f"Performance evaluation shows that the scheme {lead}: a report costs {pr:.3f} ms at the meter ({p1} EEFDA, {p2} DUDA, "
             f"{p3} Ming et al.). At the aggregator node its cost is comparable to that of the other signature-verifying schemes. "
             f"Privacy holds under the assumption that the two aggregator nodes do not collude; the communication cost per report is "
             f"higher than that of single-aggregator schemes.\n")
    L.append("## Section 8.1.4 (replace the three paragraphs 'At the Smart Meter / Aggregator Node / Control Center')\n")
    L.append(f"*Smart meter.* For D = 10 the proposed scheme needs {pr:.3f} ms per report, against {sm['MD-EDA']:.3f} ms (MD-EDA), "
             f"{sm['EEFDA']:.3f} ms (EEFDA), {sm['DUDA']:.3f} ms (DUDA) and {sm['Ming']:.3f} ms (Ming et al.). "
             f"The cost is independent of D apart from D modular additions.\n")
    dd, dr = phrase(an["DUDA"], an["Proposed"]); mm, mr = phrase(an["Ming"], an["Proposed"])
    L.append(f"*Aggregator node.* For n_a = {n_big} active meters the proposed scheme needs {an['Proposed']:.1f} ms "
             f"({head[('Proposed','AN')].mean():.3f} ms per meter): {dd} DUDA "
             f"({an['DUDA']:.1f} ms) and {mm} Ming et al. ({an['Ming']:.1f} ms), i.e. comparable; EEFDA needs {an['EEFDA']:.1f} ms "
             f"because it does not verify signatures; MD-EDA needs {an['MD-EDA']:.0f} ms"
             f"{' (assumed pairing time)' if not pairing_measured else ''}.\n")
    L.append(f"*Control center.* Checking the aggregate commitment and extracting the dimensions takes {cc['Proposed']:.3f} ms, "
             f"against {cc['MD-EDA']:.2f} ms (MD-EDA), {cc['EEFDA']:.2f} ms (EEFDA) and {cc['DUDA']:.2f} ms (DUDA). "
             f"Per-meter verification at the control center (strict mode) costs about {head[('Proposed','AN')].mean() * n_big:.1f} ms more.\n")
    L.append("## Conclusion (replace the sentence 'Performance evaluations validate ...')\n")
    L.append(f"Performance evaluations show that the proposed scheme {lead} "
             f"({100 * (1 - pr / sm['EEFDA']):.0f}% below EEFDA and {100 * (1 - pr / sm['DUDA']):.0f}% below DUDA at the meter), "
             f"while its aggregator cost is comparable to DUDA and Ming et al. Its communication cost is constant in the "
             f"number of dimensions but higher than that of single-aggregator schemes.\n")
    L.append("## Notes for the tables\n")
    L.append("* Table 3 caption: values marked with a dagger depend on an assumed pairing time; >= marks lower bounds.\n"
             "* Table 2 reference in Section 8.1.4 must read 'Table 2' (execution times), not 'Table 3'.\n")
    open(os.path.join(outdir, "suggested_text.md"), "w", encoding="utf-8").write("\n".join(L))


# --------------------------------------------------------------------------------------------- main
def parse_dims(s):
    if "-" in s and "," not in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--backend", choices=["auto", "coincurve", "pure"], default="auto")
    ap.add_argument("--paillier-bits", type=int, default=1024, help="EEFDA Paillier N bits (N^2 = ciphertext of 2*bits); Texp = pow(x, e, N^2), |e| = N bits")
    ap.add_argument("--duda-n-bits", type=int, default=2048, help="DUDA Paillier N bits (N^2 = 4096-bit ciphertext, as in the communication analysis)")
    ap.add_argument("--mdeda-mod-bits", type=int, default=1024, help="MD-EDA modulus bits (1024-bit ciphertext); exponent of equal length (assumption)")
    ap.add_argument("--an-scale", choices=["log", "linear"], default="log", help="y axis of Fig. 3")
    ap.add_argument("--tbp-ms", type=float, default=4.21, help="pairing time (ms) used when no samples file is given")
    ap.add_argument("--tbp-samples", help="file with measured pairing times in ms, one per line")
    ap.add_argument("--dims", default="1-10"); ap.add_argument("--headline-D", type=int, default=10)
    ap.add_argument("--na", default="100,200,300,400,500,600,700,800,900,1000")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--errorbar", choices=["sd", "ci"], default="sd")
    ap.add_argument("--pin", type=int, default=None, help="pin the process to this logical CPU")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default="bench_results")
    args = ap.parse_args()
    try:                                                           # Windows consoles: never crash on a non-ASCII character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.makedirs(args.outdir, exist_ok=True)
    if args.pin is not None:
        try:
            import psutil
            psutil.Process().cpu_affinity([args.pin])
        except Exception as e:
            print("could not pin CPU:", e)

    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    prims, bname, bver = build_primitives(args, rng)
    D_list, na_list = parse_dims(args.dims), [int(v) for v in args.na.split(",")]
    if args.headline_D not in D_list:
        D_list = sorted(D_list + [args.headline_D])

    # pairing: measured samples supplied by the user, else a fixed reference value (zero variance, flagged)
    pairing_measured = bool(args.tbp_samples)
    if args.tbp_samples:
        tbp = np.loadtxt(args.tbp_samples).ravel()
        pairing_note = f"measured ({len(tbp)} samples from {os.path.basename(args.tbp_samples)})"
        meta = args.tbp_samples + ".meta.json"
        if os.path.exists(meta):
            pairing_note += "; " + json.dumps(json.load(open(meta, encoding="utf-8")))
    else:
        tbp = np.array([args.tbp_ms])
        pairing_note = f"NOT measured: fixed reference value {args.tbp_ms} ms (zero variance); supply --tbp-samples"
    env = capture_env(args, bname, bver, pairing_note, pairing_measured)
    json.dump(env, open(os.path.join(args.outdir, "env.json"), "w", encoding="utf-8"), indent=2)
    print("ECC backend :", bname)
    print("pairing     :", pairing_note)

    # ---- Table 2: primitives
    raw_prim, reps_used, rows2 = {}, {}, []
    for name in ("Tpm", "Tpa", "Texp", "TexpDUDA", "TexpMDEDA", "Th", "Ta", "Tm"):
        x, reps = time_single(prims[name], args.iters, args.warmup)
        raw_prim[name], reps_used[name] = x, reps
        print(f"  {name:5s} mean {x.mean():.6f} ms  sd {x.std(ddof=1):.6f}  (reps/sample {reps})")
    raw_prim["Tbp"] = np.resize(tbp, args.iters)
    reps_used["Tbp"] = 1
    for name in ("Tpm", "Tpa", "Tbp", "Texp", "TexpDUDA", "TexpMDEDA", "Th", "Ta", "Tm"):
        s = summarize(raw_prim[name])
        rows2.append([name + ("" if pairing_measured or name != "Tbp" else " [assumed Tbp]"), s["n"], fmt(s["mean"], s["sd"]), f"[{s['ci_lo']:.4g}, {s['ci_hi']:.4g}]", f"{s['median']:.4g}",
                      f"{s['iqr']:.3g}", f"{s['min']:.4g}", f"{s['max']:.4g}", f"{s['cv']:.1f}", s["outliers"], reps_used[name]])
    write_table(os.path.join(args.outdir, "table2_primitives"),
                ["Primitive", "n", "mean ± SD (ms)", "95% CI of mean", "median", "IQR", "min", "max", "CV %", "outliers", "reps/sample"], rows2)

    # ---- composites: headline D, all schemes paired, per role
    head, raw_comp = {}, {}
    n_big = max(na_list)
    for role in ROLES:
        comp = {f"{s}|{role}": compile_seq(seq(s, role, args.headline_D, n_big), prims) for s in SCHEMES}
        res = run_composites(comp, args.iters, args.warmup, rng, tbp)
        for s in SCHEMES:
            head[(s, role)] = res[f"{s}|{role}"]
            raw_comp[f"{s}|{role}|D={args.headline_D}"] = res[f"{s}|{role}"]
        print(f"role {role}: " + ", ".join(f"{s} {head[(s, role)].mean():.3f} ms" for s in SCHEMES))

    # ---- D sweep for the proposed scheme (the only D-dependent cost)
    sm_by_D, cc_by_D = {}, {}
    for D in D_list:
        if D == args.headline_D:
            sm_by_D[D], cc_by_D[D] = head[("Proposed", "SM")], head[("Proposed", "CC")]
            continue
        comp = {"SM": compile_seq(seq("Proposed", "SM", D), prims), "CC": compile_seq(seq("Proposed", "CC", D), prims)}
        res = run_composites(comp, args.iters, args.warmup, rng, tbp)
        sm_by_D[D], cc_by_D[D] = res["SM"], res["CC"]
        raw_comp[f"Proposed|SM|D={D}"], raw_comp[f"Proposed|CC|D={D}"] = res["SM"], res["CC"]

    # ---- Table 3
    rows3 = []
    for role in ROLES:
        for s in SCHEMES:
            st = summarize(head[(s, role)])
            rows3.append([role + (" (per meter)" if role == "AN" else ""), label(s, role, pairing_measured), fmt(st["mean"], st["sd"]),
                          f"[{st['ci_lo']:.4g}, {st['ci_hi']:.4g}]", f"{st['median']:.4g}", f"{st['iqr']:.3g}", f"{st['cv']:.1f}"])
    for s in SCHEMES:                                              # whole-batch AN cost: n independent meters
        x = head[(s, "AN")]; mu, sd = x.mean(), x.std(ddof=1)
        rows3.append([f"AN (n_a={n_big})", label(s, "AN", pairing_measured), fmt(mu * n_big, sd * math.sqrt(n_big)), "-", "-", "-", f"{100 * sd / mu / math.sqrt(n_big):.1f}"])
    write_table(os.path.join(args.outdir, "table3_costs"),
                ["Role (D=%d)" % args.headline_D, "Scheme", "mean ± SD (ms)", "95% CI of mean", "median", "IQR", "CV %"], rows3)

    # ---- tests
    comps, labels = [], []
    for role in ROLES:
        for b in BASELINES:
            labels.append((role, b))
            comps.append(compare(head[(b, role)], head[("Proposed", role)], nprng, args.boot))
    p_t_h, p_w_h = holm([c["p_t"] for c in comps]), holm([c["p_w"] if not math.isnan(c["p_w"]) else 1.0 for c in comps])
    rows_t = []
    for (role, b), c, pth, pwh in zip(labels, comps, p_t_h, p_w_h):
        rows_t.append([role + (" (per meter)" if role == "AN" else ""), f"Proposed vs {label(b, role, pairing_measured)}",
                       pct(c["reduction"], c["red_lo"], c["red_hi"]),
                       ratio_txt(c["speedup"], c["sp_lo"], c["sp_hi"]), f"{c['dz']:.2f}",
                       fmt_p(c["p_t"]), fmt_p(c["p_w"]), fmt_p(pth), fmt_p(pwh)])
    write_table(os.path.join(args.outdir, "table_tests"),
                ["Role", "Comparison", "Reduction (95% CI)", "Speed-up (95% CI)", "Cohen d_z", "p paired t", "p Wilcoxon",
                 "p_Holm t", "p_Holm Wilcoxon"], rows_t)

    # ---- raw data
    with open(os.path.join(args.outdir, "raw_primitives.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); names = list(raw_prim); w.writerow(["iteration"] + names)
        for i in range(args.iters):
            w.writerow([i] + [f"{raw_prim[n][i]:.9f}" for n in names])
    with open(os.path.join(args.outdir, "raw_composites.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); names = list(raw_comp); w.writerow(["iteration"] + names)
        for i in range(args.iters):
            w.writerow([i] + [f"{raw_comp[n][i]:.9f}" for n in names])

    if args.plot:
        plot_all(args.outdir, D_list, sm_by_D, cc_by_D, head, {s: head[(s, "AN")] for s in SCHEMES}, na_list, args.errorbar,
                 args.an_scale)

    tbp_sensitivity(args.outdir, head, raw_prim, n_big, float(np.mean(tbp)), pairing_measured)
    write_manuscript_outputs(args.outdir, head, n_big, env, pairing_measured, comps)

    print("\n" + open(os.path.join(args.outdir, "table_tests.md"), encoding="utf-8").read())
    print(open(os.path.join(args.outdir, "table_tbp_sensitivity.md"), encoding="utf-8").read())
    print("outputs written to", args.outdir)


if __name__ == "__main__":
    main()
