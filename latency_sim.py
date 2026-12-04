"""Epoch-latency Monte-Carlo: single aggregator vs. our dual-aggregator architecture.

Answers the reviewer's "routing overhead / synchronisation latency of the dual-AN design".

Latency of one epoch, measured from the moment meters transmit until the CC has the result:

    L = max_j( collect_j + T_AN,j + uplink_j ) + T_CC

  collect_j : last report arrives at AN_j  (serialisation + propagation/jitter + loss/retransmit)
  T_AN,j    : AN compute (batch signature verification + aggregation), the two ANs run in PARALLEL
  uplink_j  : AN_j -> CC message (serialisation + propagation/jitter + loss/retransmit)
  T_CC      : CC compute (+ O(n) signature batch if per-meter proofs are checked, "strict" mode)

Access modes
  parallel : every meter has its own last-mile link (best case; the 2nd packet is sent back-to-back)
  shared   : all meters share one access channel that both ANs sit behind (worst case: 2x channel load)
  split    : shared channel per AN, the two ANs behind independent access networks

All CPU constants come from the paper's Table 2 timings (Tpm=0.31 ms, Tpa=0.004 ms):
AN = 2*Tpm+Tpa+Th+Ta = 0.635 ms/meter, CC base = 0.634 ms, strict CC adds 0.635 ms/meter (= 2Tpm+Tpa+Th+Ta).

Usage:  python latency_sim.py                       # table to stdout
        python latency_sim.py --plot                # + fig_latency_<mode>.(png|pdf)
"""
import argparse, math
from dataclasses import dataclass
import numpy as np

HDR_BITS = 384          # IPv6 (40 B) + UDP (8 B) per packet: the "routing" overhead per message


@dataclass(frozen=True)
class Net:
    name: str
    up_bps: float; up_prop_ms: float          # meter -> AN access link
    bh_bps: float; bh_prop_ms: float          # AN -> CC backhaul
    jitter: float; loss: float; rto_ms: float


PROFILES = [
    Net("NB-IoT / PLC",  50e3, 150, 10e6, 20, 0.50, 0.02, 1000),
    Net("LTE-M",        500e3,  50, 10e6, 20, 0.30, 0.01,  400),
    Net("LAN / fibre",   10e6,   3, 100e6, 5, 0.20, 0.001,  50),
]


@dataclass(frozen=True)
class Scheme:
    name: str
    pkts: int                 # packets per meter per round (1 = single AN, 2 = dual AN)
    pkt_bits: int
    an_bits: callable         # (n, j) -> AN->CC message bits
    an_ms_per_meter: float
    cc_ms: callable           # n -> CC compute ms


# bit counts are the measured/derived values from comm_table.py (256-bit parameters)
BITVEC = lambda n: 8 * math.ceil(n / 8)
SINGLE = Scheme("Single AN (Ming-like)", 1, 1112, lambda n, j: 1112, 0.62, lambda n: 1.24)
OURS_OPT = Scheme("Ours dual-AN, optimistic", 2, 1360, lambda n, j: 1336 + BITVEC(n), 0.635, lambda n: 0.634)
OURS_STRICT = Scheme("Ours dual-AN, strict", 2, 1360,
                     lambda n, j: 1336 + BITVEC(n) + (848 * n if j == 1 else 0), 0.635,
                     lambda n: 0.634 + 0.635 * n)
SCHEMES = [SINGLE, OURS_OPT, OURS_STRICT]


def lognorm(rng, mean, sigma, size):
    return rng.lognormal(math.log(mean) - sigma ** 2 / 2, sigma, size)


def extra(rng, net, prop, ser, rto, loss, jit, size):
    """propagation+jitter plus loss: each lost transmission costs RTO + re-serialisation + propagation."""
    k = rng.geometric(1 - loss, size) - 1
    return lognorm(rng, prop, jit, size) + k * (rto + ser + prop)


def collect(rng, net, sc, n, trials, mode):
    ser = (sc.pkt_bits + HDR_BITS) / net.up_bps * 1000
    shape = (trials, n)
    idx = np.arange(1, n + 1)
    e1 = extra(rng, net, net.up_prop_ms, ser, net.rto_ms, net.loss, net.jitter, shape)
    if sc.pkts == 1:
        slot1 = idx if mode != "parallel" else np.ones(n)
        return slot1 * ser + e1, None
    e2 = extra(rng, net, net.up_prop_ms, ser, net.rto_ms, net.loss, net.jitter, shape)
    if mode == "parallel":              # own link per meter; single radio sends the 2nd packet right after the 1st
        return ser + e1, 2 * ser + e2
    if mode == "shared":                # both copies cross the same channel: 2n slots
        s1 = 2 * idx - 1
        return s1 * ser + e1, (s1 + 1) * ser + e2
    return idx * ser + e1, (idx + 1) * ser + e2                         # split


def uplink(rng, net, bits, trials):
    ser = (bits + HDR_BITS) / net.bh_bps * 1000
    return ser + extra(rng, net, net.bh_prop_ms, ser, net.rto_ms, net.loss, net.jitter, trials)


def simulate(net, sc, n, mode="parallel", trials=400, seed=1, deadline_ms=None):
    """deadline_ms: AN stops waiting after this long and treats late meters as failed (fault tolerance).
       p_mismatch = P(the two ANs end up with different active sets) -> triggers reconciliation."""
    rng = np.random.default_rng(seed)
    a1, a2 = collect(rng, net, sc, n, trials, mode)
    c1 = a1.max(1); c2 = None if a2 is None else a2.max(1)
    p_mis = 0.0
    if deadline_ms is not None:
        if a2 is not None:
            p_mis = float(np.mean(((a1 > deadline_ms) != (a2 > deadline_ms)).any(1)))
        c1 = np.minimum(c1, deadline_ms)
        c2 = None if c2 is None else np.minimum(c2, deadline_ms)
    t_an = n * sc.an_ms_per_meter
    p1 = c1 + t_an + uplink(rng, net, sc.an_bits(n, 1), trials)
    if c2 is not None:
        p2 = c2 + t_an + uplink(rng, net, sc.an_bits(n, 2), trials)
        path = np.maximum(p1, p2)
    else:
        path = p1
    L = path + sc.cc_ms(n)
    return dict(mean=L.mean(), p95=np.percentile(L, 95), collect=np.mean(c1 if c2 is None else np.maximum(c1, c2)),
                an=t_an, cc=sc.cc_ms(n), p_mismatch=p_mis)


def degradation(net, n):
    """Extra latency of the recovery actions (ms), mean-value estimates."""
    msg = OURS_OPT.an_bits(n, 2)
    ser_msg = (msg + HDR_BITS) / net.bh_bps * 1000
    one_way = lambda bits: (bits + HDR_BITS) / net.bh_bps * 1000 + net.bh_prop_ms
    resend = net.rto_ms + one_way(msg)                                   # timeout + resend cached message
    recon = (one_way(256) + (n * 0.004 + 0.6) + one_way(msg)) + 0.634   # request + re-aggregate + resend + CC
    timeout = 2 * net.rto_ms
    mc = simulate(net, OURS_OPT, n, "parallel", 300)
    failover = timeout + mc["collect"] + mc["an"] + one_way(msg)         # standby: detect, meters re-send, re-aggregate
    return dict(resend=resend, reconcile=recon, failover=failover)


def table(ns=(100, 500, 1000), mode="parallel", trials=400, deadline=None):
    out = []
    for net in PROFILES:
        dl = f", AN deadline {deadline:g} ms" if deadline else ""
        out.append(f"\n### {net.name}  (mode={mode}; uplink {net.up_bps/1e3:g} kbps, backhaul {net.bh_bps/1e6:g} Mbps, "
                   f"loss {net.loss:.1%}, RTO {net.rto_ms:g} ms{dl})")
        out.append("| n | scheme | mean (ms) | p95 (ms) | collect | AN | CC | penalty vs single (mean) |"
                   + (" P(set mismatch) |" if deadline else ""))
        out.append("|---:|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if deadline else ""))
        for n in ns:
            base = None
            for sc in SCHEMES:
                r = simulate(net, sc, n, mode, trials, deadline_ms=deadline)
                if base is None:
                    base = r["mean"]
                pen = "-" if sc is SINGLE else f"{r['mean'] - base:+.0f} ms ({r['mean'] / base:.2f}x)"
                mis = (f" {r['p_mismatch']:.1%} |" if deadline and sc.pkts == 2 else (" - |" if deadline else ""))
                out.append(f"| {n} | {sc.name} | {r['mean']:.0f} | {r['p95']:.0f} | {r['collect']:.0f} | "
                           f"{r['an']:.0f} | {r['cc']:.0f} | {pen} |" + mis)
    return "\n".join(out)


def degradation_table(n=1000):
    out = [f"\n### Recovery-action latency at n={n} (mean-value estimates)",
           "| profile | lost AN->CC msg (resend) | active-set reconciliation | failover to standby |",
           "|---|---:|---:|---:|"]
    for net in PROFILES:
        d = degradation(net, n)
        out.append(f"| {net.name} | +{d['resend']:.0f} ms | +{d['reconcile']:.0f} ms | +{d['failover']:.0f} ms |")
    return "\n".join(out)


def plot(mode, trials=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = [100, 200, 400, 600, 800, 1000]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=False)
    cols = {SINGLE.name: "black", OURS_OPT.name: "tab:blue", OURS_STRICT.name: "tab:red"}
    for ax, net in zip(axes, PROFILES):
        for sc in SCHEMES:
            rs = [simulate(net, sc, n, mode, trials) for n in ns]
            ax.plot(ns, [r["mean"] for r in rs], "-o", ms=3, color=cols[sc.name], label=sc.name + " (mean)")
            ax.plot(ns, [r["p95"] for r in rs], ":", color=cols[sc.name], label=sc.name + " (p95)")
        ax.set_title(net.name, fontsize=10); ax.set_xlabel("Meters per cluster n"); ax.set_yscale("log")
        ax.grid(alpha=.3, which="both")
    axes[0].set_ylabel("Epoch latency (ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7, loc="lower center", frameon=False)
    fig.suptitle(f"Epoch latency, single vs dual aggregator (access mode: {mode})", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(f"fig_latency_{mode}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true"); ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--modes", nargs="+", default=["parallel", "shared"], choices=["parallel", "shared", "split"])
    ap.add_argument("--deadline", type=float, default=None, help="AN collection deadline in ms")
    ap.add_argument("--ns", type=int, nargs="+", default=[100, 500, 1000])
    a = ap.parse_args()
    for m in a.modes:
        print(table(tuple(a.ns), mode=m, trials=a.trials, deadline=a.deadline))
    print(degradation_table())
    if a.plot:
        for m in a.modes:
            plot(m)
        print("\nwrote fig_latency_<mode>.(png|pdf)")
