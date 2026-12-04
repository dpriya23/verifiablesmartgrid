#!/usr/bin/env python3
"""Measure the time of one bilinear pairing and write it in the format bench_stats.py --tbp-samples expects.

  python measure_pairing.py --n 500 --out pairing_ms.txt
  python bench_stats.py --tbp-samples pairing_ms.txt --plot --outdir results

Why this exists (reviewer comment 3): pairing time was a fixed literature value (4.21 ms), so everything that depends on it
(MD-EDA and Zuo et al. at the aggregator and the control center) had no variance and was not measured on the evaluation platform.

IMPORTANT -- what counts as a fair measurement
  The other primitives are timed with C code (libsecp256k1 via coincurve, gmpy2).  A pairing must be timed with a C library
  as well (e.g. mcl, blst, PBC).  The only backend this script can use without compiling anything is the pure-Python
  `py_ecc` package; it is 100-1000x slower than a C pairing, so by default the script REFUSES to use it (--allow-pure writes
  the samples anyway and marks them as pure Python; do not mix those with C timings in the paper).
  If you have timings from a C library, put one value in milliseconds per line in a text file and pass it to
  bench_stats.py with --tbp-samples; you may add <file>.meta.json = {"library": "...", "curve": "..."} to record the source.
  If you cannot measure a pairing, keep the literature value, say so in the paper, and use table_tbp_sensitivity.* (it shows
  for which pairing times the conclusions would change).

The py_ecc code path has a self-check (bilinearity e(aP,bQ) = e(P,Q)^(ab)); the plumbing is unit-tested with a stand-in
function, the py_ecc call itself is not exercised by the tests in this repository.
"""
import argparse, gc, json, math, statistics, sys, time

PC = time.perf_counter_ns


def timed_samples(fn, n, warmup):
    for _ in range(warmup):
        fn()
    out = []
    gc.disable()
    try:
        for _ in range(n):
            t0 = PC(); fn(); out.append((PC() - t0) / 1e6)
    finally:
        gc.enable()
    return out


def py_ecc_backend():
    try:
        from importlib import metadata
        try:
            from py_ecc.optimized_bn128 import G1, G2, multiply, pairing
        except ImportError:
            from py_ecc.bn128 import G1, G2, multiply, pairing
        ver = metadata.version("py_ecc")
    except ImportError:
        raise SystemExit("py_ecc is not installed (pip install py_ecc) and no C pairing library is available here.")
    P, Q = multiply(G1, 5), multiply(G2, 7)
    base = pairing(G2, G1)
    if pairing(multiply(G2, 3), multiply(G1, 2)) != base ** 6:      # self-check: bilinearity
        raise SystemExit("py_ecc self-check failed (pairing is not bilinear); refusing to time it.")
    return (lambda: pairing(Q, P)), {"library": "py_ecc " + ver, "curve": "BN128 (alt_bn128)", "implementation": "pure Python"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="pairing_ms.txt")
    ap.add_argument("--allow-pure", action="store_true", help="accept the pure-Python backend (NOT comparable with C timings)")
    args = ap.parse_args(argv)
    if not args.allow_pure:
        print("This script can only time the pure-Python py_ecc pairing, which is not comparable with the C-library timings of the\n"
              "other primitives.  Measure a pairing with a C library and pass its samples to bench_stats.py --tbp-samples, or rerun\n"
              "with --allow-pure to record the pure-Python time anyway.  (See the docstring of this file.)")
        return 2
    fn, meta = py_ecc_backend()
    xs = timed_samples(fn, args.n, args.warmup)
    open(args.out, "w", encoding="utf-8").write("\n".join(f"{x:.6f}" for x in xs) + "\n")
    json.dump(meta, open(args.out + ".meta.json", "w", encoding="utf-8"))
    print(f"{len(xs)} samples, mean {statistics.mean(xs):.3f} ms, sd {statistics.stdev(xs):.3f} ms -> {args.out}")
    print("WARNING: pure-Python timing; do not combine with C-library timings of the other primitives.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
