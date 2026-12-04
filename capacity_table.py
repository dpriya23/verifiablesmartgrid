"""Packing capacity: how many dimensions fit one packed scalar without wrap-around modulo q.

Condition (Lemma 1 of the paper): x_base >= n_max*m_max + 1  and  x_base**D <= q.
With x_base = 2**b, b = bitlength(n_max*m_max):   D_max = floor(floor(log2 q) / b).

    python capacity_table.py                       # markdown
    python capacity_table.py --latex > cap.tex     # LaTeX tabular
    python capacity_table.py --n 800 --m 20000     # your own parameters
"""
import argparse

CURVES = {"P-256 / secp256k1 (|q|=256)": 255, "P-384 (|q|=384)": 383, "P-521 (|q|=521)": 520}   # floor(log2 q)

SCENARIOS = [  # (label, n_max, m_max)
    ("n=1000, m_max=10^6 (reviewer's setting)", 1000, 10**6),
    ("n=1000, m_max=10^4", 1000, 10**4),
    ("n=500,  m_max=5x10^4", 500, 5 * 10**4),
    ("n=100,  m_max=10^6", 100, 10**6),
    ("n=100,  m_max=10^4", 100, 10**4),
]

def bits(n, m): return (n * m).bit_length()

def rows(scen=SCENARIOS):
    out = []
    for label, n, m in scen:
        b = bits(n, m)
        out.append((label, b, [fl // b for fl in CURVES.values()]))
    return out

def markdown(scen=SCENARIOS):
    hdr = "| Setting | b = bits/dim | " + " | ".join("D_max " + c for c in CURVES) + " |"
    lines = [hdr, "|---|---:|" + "---:|" * len(CURVES)]
    lines += [f"| {l} | {b} | " + " | ".join(map(str, ds)) + " |" for l, b, ds in rows(scen)]
    return "\n".join(lines)

def latex(scen=SCENARIOS):
    cols = "".join("c" for _ in CURVES)
    out = [r"\begin{tabular}{lc" + cols + "}", r"\toprule",
           "Setting & $b$ & " + " & ".join(r"$D_{\max}$ (" + c.split(" (")[0] + ")" for c in CURVES) + r" \\", r"\midrule"]
    for (label, n, m), (_, b, ds) in zip(scen, rows(scen)):
        lab = f"$n_{{\\max}}={n}$, $m_{{\\max}}={m}$"
        out.append(f"{lab} & {b} & " + " & ".join(map(str, ds)) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true"); ap.add_argument("--n", type=int); ap.add_argument("--m", type=int)
    a = ap.parse_args()
    sc = [(f"n={a.n}, m_max={a.m}", a.n, a.m)] if a.n and a.m else SCENARIOS
    print(latex(sc) if a.latex else markdown(sc))
