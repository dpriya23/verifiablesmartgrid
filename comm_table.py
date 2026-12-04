"""Regenerates the communication-overhead table and figures for the revised paper.

  python comm_table.py            # prints markdown, writes comm_table.tex / comm_table.csv
  python comm_table.py --plot     # also writes fig_comm_vs_D.(png|pdf), fig_an_to_cc.(png|pdf)

Bit counts for OUR scheme are measured from real serialised messages (scheme.to_wire), not assumed.
Baseline numbers are the published ones (or the stated analytical derivation); every extrapolation
is labelled.  Per-meter, per-round, meter -> aggregator(s) unless stated otherwise.
"""
import argparse, csv, math, time

# ---- our scheme: measured ------------------------------------------------------------------
def measured_ours(n=100):
    from scheme import setup, SmartMeter, AggregatorNode, ControlCenter
    p = setup(10, n, 1000)
    ms = [SmartMeter(i + 1, p) for i in range(n)]
    ids = [m.id for m in ms]; pks = {m.id: m.pk for m in ms}
    an1, an2 = AggregatorNode(1, p, pks, ids), AggregatorNode(2, p, pks, ids)
    now = int(time.time())
    pairs = [m.report([5] * 10, now) for m in ms]
    r1 = [a for a, _ in pairs]; r2 = [b for _, b in pairs]
    m_plain, _ = an2.aggregate(r2, now, 1, with_proofs=False)
    m_proof, _ = an1.aggregate(r1, now, 1, with_proofs=True)
    return dict(
        per_an_with_e=len(r1[0].to_wire(True)) * 8,
        per_an_no_e=len(r1[0].to_wire(False)) * 8,
        an_fixed=len(m_plain.to_wire(False)) * 8 - 8 * math.ceil(n / 8),
        proof_per_meter=(len(m_proof.to_wire(True)) - len(m_proof.to_wire(False))) * 8 // n)

M = measured_ours()
OURS_PAPER = 2 * M["per_an_with_e"]          # 3232 (as in the submitted paper, with e)
OURS_OPT = 2 * M["per_an_no_e"]              # 2720 (e dropped: verifiers recompute it)

# ---- baselines (published / derived) -------------------------------------------------------
PAILLIER_CT, DUDA_CT = 2048, 4608
MD_EDA = 1248
MING_PUB, MING_256 = 704, 3 * 264 + 256 + 64      # 3 points + 1 scalar + ID/TS, 160-bit -> 256-bit
ZUO_ENC = 2144                                     # encryption-phase message as published

def rows(D=10):
    return [
        # name, bits, basis, TTP
        ("EEFDA, native (D encryptions)",       D * PAILLIER_CT, "extrapolated by D (reviewer-flagged)", "No"),
        ("EEFDA, packed (best case)",           PAILLIER_CT,     "our variant: 1 ciphertext, D slots",   "No"),
        ("DUDA, native (D encryptions)",        D * DUDA_CT,     "extrapolated by D (reviewer-flagged)", "Yes"),
        ("DUDA, packed (best case)",            DUDA_CT,         "our variant: 1 ciphertext, D slots",   "Yes"),
        ("MD-EDA [25]",                         MD_EDA,          "published, genuinely multidimensional", "Yes"),
        ("Ming et al. [18], as published",      MING_PUB,        "160-bit curve (~80-bit security)",     "Yes"),
        ("Ming et al. [18], at 256-bit",        MING_256,        "re-sized by us: 3|G|+|Zq|+|ID|",       "Yes"),
        ("Zuo et al. [5], encryption phase",    ZUO_ENC,         "published (512-bit pairing)",          "No"),
        ("Ours, as submitted",                  OURS_PAPER,      "measured: 2 x (2|G|+4|Zq|+|ID|)",      "No"),
        ("Ours, optimised (no redundant e)",    OURS_OPT,        "measured: 2 x (2|G|+3|Zq|+|ID|)",      "No"),
    ]

def an_to_cc(n):
    fixed, proof = M["an_fixed"], M["proof_per_meter"]
    bitvec = 8 * math.ceil(n / 8)
    return {
        "Single-AN schemes (Ming/MD-EDA-like)": 1112,
        "Zuo [5] (published)": 2144,
        "Ours, optimistic (and strict AN2)": fixed + bitvec,
        "Ours, strict AN1 (with per-meter proofs)": fixed + bitvec + proof * n,
    }

def markdown(D=10):
    out = ["| Scheme | Bits / meter / round (D=%d) | Basis | TTP |" % D, "|---|---:|---|---|"]
    out += [f"| {a} | {b:,} | {c.replace(chr(124), chr(92) + chr(124))} | {d} |" for a, b, c, d in rows(D)]
    return "\n".join(out)

def latex(D=10):
    esc = lambda s: s.replace("&", r"\&").replace("|", "$|$").replace("_", r"\_")
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Per-meter communication per reporting round, $D=%d$. Rows marked ``native'' extrapolate "
             r"single-dimension schemes by $D$; ``packed'' rows are the best case with one ciphertext.}" % D,
             r"\label{tab:comm}", r"\small", r"\begin{tabular}{lrcc}", r"\toprule",
             r"Scheme & Bits & Basis & TTP \\", r"\midrule"]
    for a, b, c, d in rows(D):
        lines.append(f"{esc(a)} & {b:,} & {esc(c)} & {d} \\\\".replace(",", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ds = list(range(1, 21))
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    sty = [("EEFDA native", lambda D: D * PAILLIER_CT, "tab:green", "--", "x"),
           ("DUDA native", lambda D: D * DUDA_CT, "tab:orange", "--", "^"),
           ("EEFDA packed", lambda D: PAILLIER_CT, "tab:green", "-", "x"),
           ("DUDA packed", lambda D: DUDA_CT, "tab:orange", "-", "^"),
           ("MD-EDA", lambda D: MD_EDA, "tab:red", "-", "s"),
           ("Ming (256-bit)", lambda D: MING_256, "tab:purple", "-", "d"),
           ("Zuo (encryption phase)", lambda D: ZUO_ENC, "tab:brown", "-", "v"),
           ("Ours (as submitted)", lambda D: OURS_PAPER, "tab:blue", "-", "o"),
           ("Ours (optimised)", lambda D: OURS_OPT, "tab:blue", ":", "o")]
    for name, f, c, ls, mk in sty:
        ax.plot(Ds, [f(D) for D in Ds], ls, color=c, marker=mk, ms=4, lw=1.4, label=name)
    ax.set_yscale("log"); ax.set_xlabel("Data dimensions D"); ax.set_ylabel("Bits per meter per round")
    ax.set_xticks(range(2, 21, 2)); ax.grid(alpha=.3, which="both")
    ax.set_title("Meter-side communication (dashed: extrapolated native baselines)", fontsize=10)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"fig_comm_vs_D.{ext}", dpi=200)
    plt.close(fig)

    ns = [100, 200, 400, 600, 800, 1000]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    keys = list(an_to_cc(100).keys())
    cols = ["black", "tab:brown", "tab:blue", "tab:red"]
    for k, c in zip(keys, cols):
        ax.plot(ns, [an_to_cc(n)[k] / 8000 for n in ns], marker="o", ms=4, color=c, label=k)
    ax.set_yscale("log"); ax.set_xlabel("Smart meters per cluster n"); ax.set_ylabel("Aggregator → CC message (kB)")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    ax.set_title("Aggregator-to-CC traffic: per-meter proofs make strict mode O(n)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"fig_an_to_cc.{ext}", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plot", action="store_true")
    ap.add_argument("-D", type=int, default=10); a = ap.parse_args()
    print(markdown(a.D))
    print("\nMeasured from real messages:", M)
    print("\nAN -> CC bits at n=1000:", {k: v for k, v in an_to_cc(1000).items()})
    open("comm_table.tex", "w").write(latex(a.D))
    with open("comm_table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "bits", "basis", "ttp"]); w.writerows(rows(a.D))
    if a.plot:
        plot(); print("wrote fig_comm_vs_D.(png|pdf), fig_an_to_cc.(png|pdf)")
