"""End-to-end demo: honest run, meter dropout, and attack scenarios."""
import copy, random, time
from ecc import G, N
from scheme import *

D, N_METERS, M_MAX = 4, 20, 1000
params = setup(D, N_METERS, M_MAX)
meters = [SmartMeter(i + 1, params) for i in range(N_METERS)]
ids = [m.id for m in meters]
pks = {m.id: m.pk for m in meters}
an1, an2 = (AggregatorNode(j, params, pks, ids) for j in (1, 2))
cc = ControlCenter(params, pks, {1: an1.pk, 2: an2.pk}, ids)
NOW = int(time.time())


def run_round(active_meters, epoch=1, tamper=None):
    now = NOW + epoch          # fresh timestamp per round (replay cache)
    data = {m.id: [random.randint(0, M_MAX) for _ in range(D)] for m in active_meters}
    r1, r2 = [], []
    for m in active_meters:
        a, b = m.report(data[m.id], now)
        r1.append(a); r2.append(b)
    if tamper == "forged_sig":                       # SM 1's report modified in transit
        r1[0].C = r1[0].C + G
    msg1, rej1 = an1.aggregate(r1, now, epoch)
    msg2, rej2 = an2.aggregate(r2, now, epoch)
    if tamper == "an_shift_sum":                     # AN1 adds a bogus offset to its share
        msg1.S = (msg1.S + 5) % N
        msg1.sig_R, msg1.sig_sigma, _ = schnorr_sign(an1.sk, an1.pk, *msg1.body())
    if tamper == "an_fake_cagg":                     # AN1 fabricates C_agg (and re-signs)
        msg1.C_agg = msg1.C_agg + G
        msg1.sig_R, msg1.sig_sigma, _ = schnorr_sign(an1.sk, an1.pk, *msg1.body())
    expected = [sum(v[d] for v in data.values()) for d in range(D)]
    return cc.process(msg1, msg2), expected, (rej1, rej2)


random.seed(1)
print("== honest round, all 20 meters ==")
res, exp, _ = run_round(meters)
print(res.ok, res.sums, "expected", exp, "->", "MATCH" if res.sums == exp else "MISMATCH")

print("\n== 5 meters fail (no re-initialisation needed) ==")
res, exp, _ = run_round(meters[:15], epoch=2)
print(res.ok, res.sums, "expected", exp, "->", "MATCH" if res.sums == exp else "MISMATCH",
      "| active:", len(res.active_ids))

print("\n== attacks ==")
res, _, rej = run_round(meters, epoch=3, tamper="forged_sig")
print("tampered meter report  ->", "CC ok" if res.ok else "rejected", "| AN rejected:", rej[0])
res, *_ = run_round(meters, epoch=4, tamper="an_shift_sum")
print("AN1 shifts its share   ->", res.ok, res.reason)
res, *_ = run_round(meters, epoch=5, tamper="an_fake_cagg")
print("AN1 forges C_agg       ->", res.ok, res.reason)
a, _ = meters[0].report([1] * D, NOW + 6)
an1.aggregate([a], NOW + 6, 6)
_, rej = an1.aggregate([a], NOW + 6, 7)
print("replayed report        ->", rej)
_, rej = an1.aggregate([meters[1].report([1] * D, NOW - 10_000)[0]], NOW + 8, 8)
print("stale timestamp        ->", rej)

print("\n== timings (pure Python, per operation) ==")
t = time.perf_counter(); rp = [meters[0].report([5] * D, NOW) for _ in range(20)]
print(f"smart meter report : {(time.perf_counter() - t) / 20 * 1000:.2f} ms")
batch = [m.report([5] * D, NOW + 100)[0] for m in meters]
t = time.perf_counter(); an1.aggregate(batch, NOW + 100, 9)
print(f"AN (n=20)          : {(time.perf_counter() - t) * 1000:.1f} ms")
