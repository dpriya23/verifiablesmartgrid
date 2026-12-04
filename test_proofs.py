"""Executable counterparts of the paper's security proofs.

  Binding          : the DLP extractor of Lemma 2 / Theorem 3 (Eq. 31) really recovers log_G H
  Perfect privacy  : exhaustive enumeration in a toy group confirms Theorem 1 (views depend only on the leakage)
  Batch soundness  : Lemma 3
  Replay / freshness: Lemma 4 (window boundaries, replayed AN messages, replayed per-meter reports)
"""
import itertools, time, unittest
from collections import Counter
from dataclasses import replace

from ecc import G, N, rand_scalar
from scheme import *
from protocol import Coordinator


def make_system(h=None, n=6, D=3, mm=500):
    p = setup(D, n, mm)
    if h is not None:                                     # embed a KNOWN trapdoor: only for the experiment
        p = replace(p, H=h * G)
    ms = [SmartMeter(i + 1, p) for i in range(n)]
    ids = [m.id for m in ms]; pks = {m.id: m.pk for m in ms}
    a1, a2 = AggregatorNode(1, p, pks, ids), AggregatorNode(2, p, pks, ids)
    cc = ControlCenter(p, pks, {1: a1.pk, 2: a2.pk}, ids)
    return p, ms, a1, a2, cc


class Binding(unittest.TestCase):
    def test_pedersen_extractor(self):
        h = rand_scalar(); H = h * G
        m, r, m2 = 12345, rand_scalar(), 999
        C = m * G + r * H
        r2 = (r + (m - m2) * pow(h, -1, N)) % N          # second opening: needs the trapdoor h
        self.assertEqual(m2 * G + r2 * H, C)
        self.assertEqual((-(m - m2) * pow(r - r2, -1, N)) % N, h)      # B's output

    def test_eq31_forgery_gives_dlog(self):
        """A malicious AN1 that can satisfy Eq.(31) with (S',R') != (S,R) hands B the discrete log of H."""
        h = rand_scalar()
        p, ms, a1, a2, cc = make_system(h)
        now = int(time.time())
        pairs = [m.report([7, 8, 9], now) for m in ms]
        m1, _ = a1.aggregate([a for a, _ in pairs], now, 1)
        m2, _ = a2.aggregate([b for _, b in pairs], now, 1)
        S, R = m1.S, m1.R                                  # honest values B knows
        delta = 424242
        m1.S = (S + delta) % N
        m1.R = (R - delta * pow(h, -1, N)) % N             # forged pair; needs h
        m1.sig_R, m1.sig_sigma, _ = schnorr_sign(a1.sk, a1.pk, *m1.body())
        self.assertTrue(cc.process(m1, m2).ok)             # the CC is fooled ...
        extracted = (-(m1.S - S) * pow(m1.R - R, -1, N)) % N
        self.assertEqual(extracted, h)                     # ... and B extracts log_G H from the forgery

    def test_without_trapdoor_modifications_are_caught(self):
        p, ms, a1, a2, cc = make_system()
        now = int(time.time())
        pairs = [m.report([1, 2, 3], now) for m in ms]
        m1, _ = a1.aggregate([a for a, _ in pairs], now, 1)
        m2, _ = a2.aggregate([b for _, b in pairs], now, 1)
        for dS, dR in [(1, 0), (0, 1), (5, 7)]:
            f = AggregateMsg(m1.an_index, m1.epoch, (m1.S + dS) % N, (m1.R + dR) % N, m1.C_agg,
                             m1.active_bits, None, 0, m1.proofs)
            f.sig_R, f.sig_sigma, _ = schnorr_sign(a1.sk, a1.pk, *f.body())
            self.assertFalse(cc.process(f, m2).ok)


class PerfectPrivacy(unittest.TestCase):
    """Exhaustive check of Theorem 1 in a toy group Z_7 (G=1, H=3).  Hiding is a statistical identity,
    so it does not depend on the group being hard."""
    q, h = 7, 3

    def an_view(self, M):                       # what AN1 sees for one meter: (s1, rho1, C)
        q, h = self.q, self.h
        return Counter((s1, rho1, (M + r * h) % q) for s1, rho1, r in itertools.product(range(q), repeat=3))

    def test_single_aggregator_view_independent_of_input(self):
        ref = self.an_view(0)
        for M in range(self.q):
            self.assertEqual(self.an_view(M), ref)

    def cc_an1_view(self, M1, M2):              # coalition {CC, AN1}, two honest meters
        q, h = self.q, self.h
        c = Counter()
        for s1a, s1b, pa, pb, ra, rb in itertools.product(range(q), repeat=6):
            S2 = ((M1 - s1a) + (M2 - s1b)) % q
            R2 = ((ra - pa) + (rb - pb)) % q
            c[(s1a, pa, s1b, pb, S2, R2, (M1 + ra * h) % q, (M2 + rb * h) % q)] += 1
        return c

    def test_cc_plus_an1_view_depends_only_on_the_sum(self):
        q = self.q
        ref = self.cc_an1_view(1, 2)
        self.assertEqual(self.cc_an1_view(0, 3), ref)           # same sum (mod q)
        self.assertEqual(self.cc_an1_view(5, 5), ref)           # 10 = 3 (mod 7)
        self.assertNotEqual(self.cc_an1_view(1, 3), ref)        # different sum is (correctly) distinguishable

    def test_both_aggregators_break_privacy(self):
        # honest limitation: the two shares together are the packed reading
        p, ms, a1, a2, cc = make_system()
        a, b = ms[0].report([4, 5, 6], int(time.time()))
        self.assertEqual((a.s + b.s) % N, pack([4, 5, 6], p.xbase))


class BatchSoundness(unittest.TestCase):
    def test_single_bad_signature_never_slips_through(self):
        p, ms, a1, a2, cc = make_system(n=8)
        now = int(time.time())
        for _ in range(25):
            reps = [m.report([1, 1, 1], now)[0] for m in ms]
            k = _ % len(reps)
            reps[k].sigma = (reps[k].sigma + 1 + _) % N
            items = [(a1.meter_pks[r.meter_id], r.R, r.sigma, r.sig_parts()) for r in reps]
            self.assertFalse(schnorr_batch_verify(items))

    def test_trusting_transmitted_e_would_be_forgeable(self):
        p, ms, a1, a2, cc = make_system()
        m = ms[0]; parts = meter_sig_parts(5 * G, m.id, 1)
        sigma, e = 1234, 5678
        R = sigma * G - e * m.pk                                  # passes "sigma G - e PK = R" with chosen e
        self.assertEqual(sigma * G - e * m.pk, R)
        self.assertFalse(schnorr_verify(m.pk, R, sigma, parts))   # our verifier recomputes e: rejects


class Replay(unittest.TestCase):
    def test_window_boundaries(self):
        p, ms, a1, a2, cc = make_system(n=6)
        W, now = p.ts_window, 1_700_000_000
        cases = {1: now - W, 2: now - W - 1, 3: now + W, 4: now + W + 1}
        reps = [ms[i - 1].report([1, 1, 1], ts)[0] for i, ts in cases.items()]
        _, rej = a1.aggregate(reps, now, 1)
        self.assertNotIn(1, rej); self.assertNotIn(3, rej)
        self.assertIn(2, rej); self.assertIn(4, rej)

    def test_clock_skew_budget(self):
        """Meter clock offset theta (clock = true + theta), one-way delay delta.
        TS = t_send + theta, AN receives at t_send + delta  =>  accepted iff |delta - theta| <= W.
        Design rule (all sign combinations): W >= theta_max + delta_max."""
        p, ms, a1, a2, cc = make_system(n=4)
        W, now = p.ts_window, 1_700_000_000
        cases = [(5, 30), (-250, 40), (250, 60), (-250, 60), (-W, 0), (W + 1, 0), (0, W + 1), (W // 2, -W // 2 + 1)]
        for theta, delta in cases:
            fresh = AggregatorNode(1, p, a1.meter_pks, a1.ordered_ids)
            t_send = now - delta                                        # AN receives at `now`
            r = ms[0].report([1, 1, 1], t_send + theta)[0]
            _, rej = fresh.aggregate([r], now, 1)
            self.assertEqual(1 not in rej, abs(delta - theta) <= W, (theta, delta))
            if abs(theta) + max(delta, 0) <= W:                         # sufficient condition => always accepted
                self.assertNotIn(1, rej, (theta, delta))

    def test_duplicate_report_accepted_once(self):
        p, ms, a1, a2, cc = make_system()
        now = int(time.time())
        r = ms[0].report([1, 1, 1], now)[0]
        _, rej = a1.aggregate([r], now, 1); self.assertEqual(rej, {})
        _, rej = a1.aggregate([r], now, 2); self.assertEqual(rej[1], "replay/duplicate")

    def test_replayed_an_pair_rejected_by_cc(self):
        p, ms, a1, a2, cc = make_system()
        now = int(time.time())
        pairs = [m.report([1, 2, 3], now) for m in ms]
        m1, _ = a1.aggregate([a for a, _ in pairs], now, 1)
        m2, _ = a2.aggregate([b for _, b in pairs], now, 1)
        self.assertTrue(cc.process(m1, m2).ok)
        self.assertEqual(cc.process(m1, m2).code, "STALE_EPOCH")      # AN->CC replay

    def test_colluding_ans_cannot_recount_old_reports(self):
        p, ms, a1, a2, cc = make_system()
        now = int(time.time())
        pairs = [m.report([1, 2, 3], now) for m in ms]
        r1, r2 = [a for a, _ in pairs], [b for _, b in pairs]
        m1, _ = a1.aggregate(r1, now, 1); m2, _ = a2.aggregate(r2, now, 1)
        self.assertTrue(cc.process(m1, m2, now=now).ok)
        # epoch 2: both (malicious) ANs re-submit the old signed reports
        n1 = a1._build_msg(r1, 2, True); n2 = a2._build_msg(r2, 2, False)
        self.assertEqual(cc.process(n1, n2, now=now + 900).code, "REPLAYED_PROOF")

    def test_stale_proof_rejected_by_cc(self):
        p, ms, a1, a2, cc = make_system()
        now = int(time.time())
        loose = replace(p, ts_window=10 ** 7)                           # ANs misconfigured / malicious
        la1 = AggregatorNode(1, loose, a1.meter_pks, a1.ordered_ids); la1.sk, la1.pk = a1.sk, a1.pk
        la2 = AggregatorNode(2, loose, a1.meter_pks, a1.ordered_ids); la2.sk, la2.pk = a2.sk, a2.pk
        pairs = [m.report([1, 2, 3], now - 5000) for m in ms]
        m1, _ = la1.aggregate([a for a, _ in pairs], now, 1); m2, _ = la2.aggregate([b for _, b in pairs], now, 1)
        self.assertEqual(cc.process(m1, m2, now=now).code, "STALE_PROOF")


if __name__ == "__main__":
    unittest.main(verbosity=2)
