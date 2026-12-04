#!/usr/bin/env python3
"""Computes every number of the Performance Evaluation section and writes it as LaTeX macros / tables.

  python make_eval_tables.py                      # default: Table-2 timings of the paper, n_a = 1000, D = 10
  python make_eval_tables.py --Tpm 0.28 --na 500  # recompute everything with other timings / cluster size

Output (directory eval_tables/):
  numbers.tex        \\newcommand macros used in the prose (e.g. \\ANprop = 635.0)
  comp_numeric.tex   computation per role (SM, AN at n_a, CC) for all six schemes
  an_scaling.tex     aggregator cost versus n_a
  comm_table.tex     per-meter communication per round, native vs packed baselines
  an_cc.tex          aggregator -> control-centre traffic
  latency.tex        epoch latency, single vs dual aggregator (simulation, parallel access)
  recovery.tex       latency cost of the recovery actions
All costs are operation counts x primitive timings (Section 8.1); Ming and Zuo entries marked >= are lower bounds
because the paper's Table 2 has no timing for map-to-point hashing or the discrete-log step.
"""
import argparse, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comm_table as ct          # noqa: E402  (measured message sizes of our scheme)
import latency_sim as ls         # noqa: E402  (dual-AN latency model)

DEFAULT_T = dict(Tpm=0.31, Tpa=0.004, Tbp=4.21, Texp=0.88, Th=0.01, Ta=0.001, Tm=0.001)
SCHEMES = ("Proposed", "MD-EDA", "EEFDA", "DUDA", "Ming", "Zuo")


# ------------------------------------------------------------------------------------------ computation model
def ops(scheme, role, D, na):
    """Operation counts (name, count) exactly as in Section 8.1; AN counts are for all n_a active meters."""
    n = na
    S = {
        ("Proposed", "SM"): [("Tpm", 3), ("Tpa", 1), ("Th", 2), ("Ta", D), ("Tm", D - 1)],
        ("MD-EDA", "SM"): [("TexpMDEDA", 1), ("Tpm", 1), ("Th", 1)],
        ("EEFDA", "SM"): [("Texp", 2), ("Th", 2)],
        ("DUDA", "SM"): [("TexpDUDA", 2), ("Tpm", 1), ("Th", 1)],
        ("Ming", "SM"): [("Tpm", 4)],                                       # 4 point multiplications [18]
        ("Zuo", "SM"): [("Texp", 4), ("Tm", D)],                            # lower bound: 4 exp. (+ map-to-point) [5]
        ("Proposed", "AN"): [("Tpm", 2 * n), ("Tpa", n), ("Th", n), ("Ta", n)],
        ("MD-EDA", "AN"): [("Tbp", n), ("Th", n), ("Ta", n)],
        ("EEFDA", "AN"): [("Th", n), ("Ta", n)],
        ("DUDA", "AN"): [("Tpm", 2 * n), ("Th", n), ("Ta", n)],
        ("Ming", "AN"): [("Tpm", 2 * n + 2)],                               # (2w+2) point multiplications [18]
        ("Zuo", "AN"): [("Tbp", n + 1), ("Tm", 4 * (n - 1)), ("Texp", 1)],  # lower bound: no map-to-point [5]
        ("Proposed", "CC"): [("Tpm", 2), ("Tpa", 1), ("Ta", D)],
        ("MD-EDA", "CC"): [("Tbp", 2), ("TexpMDEDA", 1), ("Th", 1)],
        ("EEFDA", "CC"): [("Texp", 2), ("Th", 1)],
        ("DUDA", "CC"): [("TexpDUDA", 2), ("Tpm", 2), ("Th", 1)],
        ("Ming", "CC"): [("Tpm", 4)],                                       # + one discrete log (Pollard lambda), not in Table 2
        ("Zuo", "CC"): [("Tbp", 2 * (n + 1))],                              # lower bound: pairings only [5]
    }
    return S[(scheme, role)]


def cost(sq, T):
    return sum(c * T[n] for n, c in sq)


def lower_bound(scheme, role):
    return (scheme, role) in {("Zuo", "SM"), ("Zuo", "AN"), ("Zuo", "CC"), ("Ming", "CC")}


def an_cost(scheme, na, T, D=10):
    return cost(ops(scheme, "AN", D, na), T)


def num(v, d=None):
    if d is None:
        d = 3 if v < 10 else (2 if v < 100 else 1)
    return f"{v:.{d}f}"


# ------------------------------------------------------------------------------------------ writers
def write(path, text):
    with open(path, "w") as f:
        f.write(text if text.endswith("\n") else text + "\n")


def build(args):
    T, na, D = {k: getattr(args, k) for k in DEFAULT_T}, args.na, args.D
    # scheme-specific modular exponentiation (default: the same value as Texp, as in the original model)
    T["TexpDUDA"] = args.TexpDUDA if args.TexpDUDA is not None else T["Texp"]
    T["TexpMDEDA"] = args.TexpMDEDA if args.TexpMDEDA is not None else T["Texp"]
    out = args.outdir
    os.makedirs(out, exist_ok=True)
    macros = {}

    # ---- computation, headline
    per_meter = cost([("Tpm", 2), ("Tpa", 1), ("Th", 1), ("Ta", 1)], T)
    macros.update(nA=str(na), DD=str(D), ANperMeter=num(per_meter, 3), ANprop=num(na * per_meter, 1),
                  ANleading=num(2 * na * T["Tpm"], 1), ANrest=num(na * (T["Tpa"] + T["Th"] + T["Ta"]), 1))
    for k, na2 in (("ANpropHundred", 100), ("ANpropFiveHundred", 500)):
        macros[k] = num(na2 * per_meter, 1)
    rows = []
    for s in SCHEMES:
        sm = cost(ops(s, "SM", D, na), T)
        an = cost(ops(s, "AN", D, na), T)
        cc = cost(ops(s, "CC", D, na), T)
        cc_strict = cc + na * per_meter if s == "Proposed" else None
        macros[f"SM{s.replace('-', '')}"] = num(sm)
        macros[f"AN{s.replace('-', '')}"] = num(an, 1)
        macros[f"CC{s.replace('-', '')}"] = num(cc)
        if cc_strict is not None:
            macros["CCstrictProposed"] = num(cc_strict, 1)
        ge = lambda role, v, d=None: (r"$\ge$" if lower_bound(s, role) else "") + num(v, d)
        cc_txt = ge("CC", cc) + ("$+T_{\\mathrm{DLP}}$" if s == "Ming" else "")
        rows.append((s, ge("SM", sm), ge("AN", an, 1), cc_txt, num(cc_strict, 1) if cc_strict else "--"))
    tab = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Scheme & SM & AN ($n_a=%d$) & CC (aggregate) & CC (+ per-meter) \\" % na, r"\midrule"]
    for s, a, b, c, d in rows:
        tab.append(f"{s} & {a} & {b} & {c} & {d} \\\\")
    tab += [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "comp_numeric.tex"), "\n".join(tab))

    # ---- ratios used in the prose
    sm_ = {s: cost(ops(s, "SM", D, na), T) for s in SCHEMES}
    an_ = {s: cost(ops(s, "AN", D, na), T) for s in SCHEMES}
    cc_ = {s: cost(ops(s, "CC", D, na), T) for s in SCHEMES}
    macros.update(
        ratioANMDEDA=num(an_["MD-EDA"] / an_["Proposed"], 1), ratioANZuo=num(an_["Zuo"] / an_["Proposed"], 1),
        ratioANEEFDA=num(an_["Proposed"] / an_["EEFDA"], 0),
        pctANDUDA=num(100 * (an_["Proposed"] / an_["DUDA"] - 1), 1), pctANMing=num(100 * (an_["Proposed"] / an_["Ming"] - 1), 1),
        SMgainMDEDA=num(100 * (1 - sm_["Proposed"] / sm_["MD-EDA"]), 0), SMgainMing=num(100 * (1 - sm_["Proposed"] / sm_["Ming"]), 0),
        SMgainEEFDA=num(100 * (1 - sm_["Proposed"] / sm_["EEFDA"]), 0), SMgainDUDA=num(100 * (1 - sm_["Proposed"] / sm_["DUDA"]), 0),
        ratioCCMDEDA=num(cc_["MD-EDA"] / cc_["Proposed"], 1), ratioCCDUDA=num(cc_["DUDA"] / cc_["Proposed"], 1))

    # ---- AN versus n_a
    grid = [100, 250, 500, 750, 1000]
    tab = [r"\begin{tabular}{l" + "r" * len(grid) + "}", r"\toprule",
           "Scheme & " + " & ".join(f"$n_a={g}$" for g in grid) + r" \\", r"\midrule"]
    for s in SCHEMES:
        vals = [an_cost(s, g, T, D) for g in grid]
        pre = r"$\ge$" if lower_bound(s, "AN") else ""
        tab.append(f"{s} & " + " & ".join(pre + num(v, 1) for v in vals) + r" \\")
    tab += [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "an_scaling.tex"), "\n".join(tab))

    # ---- communication (bits per meter per round)
    prop_spec, prop_opt = ct.OURS_PAPER, ct.OURS_OPT
    macros.update(bitsProp=str(prop_spec), bitsPropOpt=str(prop_opt), bitsPerAN=str(prop_spec // 2),
                  bitsPerANOpt=str(prop_opt // 2), bitsMDEDA=str(ct.MD_EDA), bitsEEFDApacked=str(ct.PAILLIER_CT),
                  bitsDUDApacked=str(ct.DUDA_CT), bitsEEFDAnative=str(D * ct.PAILLIER_CT),
                  bitsDUDAnative=str(D * ct.DUDA_CT), bitsMingPub=str(ct.MING_PUB), bitsMingNorm=str(ct.MING_256),
                  bitsZuoEnc=str(ct.ZUO_ENC), 
                  ratioMDEDA=num(prop_spec / ct.MD_EDA, 2), ratioMDEDAopt=num(prop_opt / ct.MD_EDA, 2),
                  ratioEEFDApacked=num(prop_spec / ct.PAILLIER_CT, 2), ratioDUDApacked=num(prop_spec / ct.DUDA_CT, 2),
                  ratioMingNorm=num(prop_spec / ct.MING_256, 2), ratioZuoEnc=num(prop_spec / ct.ZUO_ENC, 2),
                  ANfixedBits=str(ct.M["an_fixed"]), proofBits=str(ct.M["proof_per_meter"]))
    comm_rows = [
        ("EEFDA [26], packed (best case)", ct.PAILLIER_CT, "one ciphertext, $D$ slots", "No"),
        ("EEFDA [26], native ($D$ encryptions)", D * ct.PAILLIER_CT, "upper bound", "No"),
        ("DUDA [27], packed (best case)", ct.DUDA_CT, "one ciphertext, $D$ slots", "Yes"),
        ("DUDA [27], native ($D$ encryptions)", D * ct.DUDA_CT, "upper bound", "Yes"),
        ("MD-EDA [25]", ct.MD_EDA, "multidimensional by design", "Yes"),
        ("Ming et al. [18], as published", ct.MING_PUB, "160-bit curve", "Yes"),
        ("Ming et al. [18], at 256-bit", ct.MING_256, "re-sized to our curve", "Yes"),
        ("Zuo et al. [5], encryption phase", ct.ZUO_ENC, "512-bit pairing group", "No"),
        ("Proposed, as specified ($e_i$ sent)", prop_spec, "two aggregators, measured", "No"),
        ("Proposed, $e_i$ recomputed", prop_opt, "two aggregators, measured", "No"),
    ]
    tab = [r"\begin{tabular}{lrll}", r"\toprule", r"Scheme & Bits & Basis & TTP \\", r"\midrule"]
    tab += [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in comm_rows]
    tab += [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "comm_table.tex"), "\n".join(tab))

    # ---- aggregator -> CC
    cc_tr = ct.an_to_cc(na)
    labels = {"Single-AN schemes (Ming/MD-EDA-like)": "Single-aggregator schemes (Ming, MD-EDA)",
              "Zuo [5] (published)": "Zuo et al. [5]",
              "Ours, optimistic (and strict AN2)": "Proposed, optimistic (and AN$_2$ in strict mode)",
              "Ours, strict AN1 (with per-meter proofs)": "Proposed, strict mode, AN$_1$ (with per-meter proofs)"}
    tab = [r"\begin{tabular}{lrr}", r"\toprule", r"Message & Bits & kB \\", r"\midrule"]
    for k, v in cc_tr.items():
        tab.append(f"{labels[k]} & {v} & {v / 8000:.2f} \\\\")
    tab += [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "an_cc.tex"), "\n".join(tab))
    macros["ANtoCCopt"] = str(list(cc_tr.values())[2])
    macros["ANtoCCstrictKB"] = f"{list(cc_tr.values())[3] / 8000:.0f}"

    # ---- latency (simulation; parameters in the table of the paper)
    tab = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Access profile & Scheme & mean & p95 & AN compute & CC compute \\", r"\midrule"]
    lat = {}
    for net in ls.PROFILES:
        for sc in (ls.SINGLE, ls.OURS_OPT, ls.OURS_STRICT):
            r = ls.simulate(net, sc, na, "parallel", 400, seed=1)
            lat[(net.name, sc.name)] = r
            tab.append(f"{net.name} & {sc.name} & {r['mean']:.0f} & {r['p95']:.0f} & {r['an']:.0f} & {r['cc']:.1f} \\\\")
        tab.append(r"\midrule")
    tab = tab[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "latency.tex"), "\n".join(tab))
    for key, net in (("NB", ls.PROFILES[0]), ("LTE", ls.PROFILES[1]), ("LAN", ls.PROFILES[2])):
        s, o, st = (lat[(net.name, sc.name)]["mean"] for sc in (ls.SINGLE, ls.OURS_OPT, ls.OURS_STRICT))
        macros.update({f"lat{key}Single": f"{s:.0f}", f"lat{key}Opt": f"{o:.0f}", f"lat{key}Strict": f"{st:.0f}",
                       f"lat{key}OptPct": f"{100 * (o / s - 1):.0f}", f"lat{key}StrictRatio": f"{st / s:.2f}"})
    # worst-case shared access channel and the split-network mitigation (LTE-M)
    net = ls.PROFILES[1]
    for mode in ("shared", "split"):
        a = ls.simulate(net, ls.SINGLE, na, mode, 300, seed=1)["mean"]
        b = ls.simulate(net, ls.OURS_OPT, na, mode, 300, seed=1)["mean"]
        macros[f"lat{mode}Single"], macros[f"lat{mode}Opt"] = f"{a / 1000:.1f}", f"{b / 1000:.1f}"
        macros[f"lat{mode}Ratio"] = f"{b / a:.2f}"
    # deadline scenario: how often do the two aggregators disagree on the active set?
    nb = ls.PROFILES[0]
    r = ls.simulate(nb, ls.OURS_OPT, na, "parallel", 300, seed=1, deadline_ms=1500)
    macros["pMismatchNB"] = f"{100 * r['p_mismatch']:.0f}"

    # ---- recovery
    tab = [r"\begin{tabular}{lrrr}", r"\toprule", r"Access profile & Resend & Reconciliation & Failover \\", r"\midrule"]
    for net in ls.PROFILES:
        d = ls.degradation(net, na)
        tab.append(f"{net.name} & +{d['resend']:.0f} ms & +{d['reconcile']:.0f} ms & +{d['failover']:.0f} ms \\\\")
        macros[f"rec{net.name.split()[0].replace('-', '')}Recon"] = f"{d['reconcile']:.0f}"
    tab += [r"\bottomrule", r"\end{tabular}"]
    write(os.path.join(out, "recovery.tex"), "\n".join(tab))

    # ---- macros
    lines = ["% generated by make_eval_tables.py -- do not edit"]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    write(os.path.join(out, "numbers.tex"), "\n".join(lines))
    return macros


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in DEFAULT_T.items():
        ap.add_argument(f"--{k}", type=float, default=v, help=f"{k} in ms (default {v})")
    ap.add_argument("--TexpDUDA", type=float, default=None, help="modular exponentiation of DUDA (4096-bit modulus); default = Texp")
    ap.add_argument("--TexpMDEDA", type=float, default=None, help="modular exponentiation of MD-EDA (1024-bit modulus); default = Texp")
    ap.add_argument("--na", type=int, default=1000)
    ap.add_argument("-D", "--D", type=int, default=10)
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_tables"))
    args = ap.parse_args()
    m = build(args)
    for k in ("ANperMeter", "ANprop", "ANleading", "ANrest", "SMProposed", "CCProposed", "CCstrictProposed",
              "bitsProp", "bitsPropOpt"):
        print(f"{k:18s} {m[k]}")
    print("written to", args.outdir)


if __name__ == "__main__":
    main()
