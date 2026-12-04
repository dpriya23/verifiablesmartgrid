import random, time, unittest
from ecc import G, N, INF
from scheme import *


class Base(unittest.TestCase):
    def setUp(self):
        self.D, self.n, self.mm = 3, 8, 500
        self.p = setup(self.D, self.n, self.mm)
        self.ms = [SmartMeter(i + 1, self.p) for i in range(self.n)]
        self.ids = [m.id for m in self.ms]
        pks = {m.id: m.pk for m in self.ms}
        self.a1, self.a2 = AggregatorNode(1, self.p, pks, self.ids), AggregatorNode(2, self.p, pks, self.ids)
        self.cc = ControlCenter(self.p, pks, {1: self.a1.pk, 2: self.a2.pk}, self.ids)
        self.now = int(time.time())

    def round(self, meters=None):
        meters = meters or self.ms
        data = {m.id: [random.randint(0, self.mm) for _ in range(self.D)] for m in meters}
        pairs = [m.report(data[m.id], self.now) for m in meters]
        m1, _ = self.a1.aggregate([a for a, _ in pairs], self.now, 1)
        m2, _ = self.a2.aggregate([b for _, b in pairs], self.now, 1)
        return m1, m2, [sum(v[d] for v in data.values()) for d in range(self.D)]


class Tests(Base):
    def test_ecc_group_law(self):
        self.assertTrue((N * G).is_inf())
        self.assertEqual(5 * G + 7 * G, 12 * G)
        self.assertTrue(self.p.H.on_curve())

    def test_pack_unpack(self):
        v = [3, 0, 499]
        self.assertEqual(unpack(pack(v, self.p.xbase), 3, self.p.xbase), v)

    def test_pedersen_homomorphism(self):
        H = self.p.H
        c = (4 * G + 9 * H) + (6 * G + 1 * H)
        self.assertEqual(c, 10 * G + 10 * H)

    def test_honest(self):
        m1, m2, exp = self.round()
        r = self.cc.process(m1, m2)
        self.assertTrue(r.ok, r.reason); self.assertEqual(r.sums, exp)

    def test_dropout(self):
        m1, m2, exp = self.round(self.ms[:5])
        r = self.cc.process(m1, m2)
        self.assertTrue(r.ok); self.assertEqual(r.sums, exp); self.assertEqual(len(r.active_ids), 5)

    def test_single_share_looks_random(self):
        a, b = self.ms[0].report([1, 2, 3], self.now)
        self.assertEqual((a.s + b.s) % N, pack([1, 2, 3], self.p.xbase))
        self.assertNotEqual(a.s, pack([1, 2, 3], self.p.xbase))

    def test_signature_forgery_with_chosen_e_fails(self):
        # attacker picks sigma, e freely and sets R = sigma*G - e*PK; verifier recomputes e -> reject
        m = self.ms[0]; C = 5 * G
        parts = meter_sig_parts(C, m.id, self.now)
        sigma, e = 12345, 678
        R = sigma * G - e * m.pk
        self.assertFalse(schnorr_verify(m.pk, R, sigma, parts))

    def test_batch_detects_bad(self):
        a, _ = self.ms[0].report([1, 1, 1], self.now)
        b, _ = self.ms[1].report([1, 1, 1], self.now)
        b.sigma = (b.sigma + 1) % N
        msg, rej = self.a1.aggregate([a, b], self.now, 1)
        self.assertIn(2, rej); self.assertEqual(bits_to_ids(msg.active_bits, self.ids), [1])

    def test_replay_and_stale(self):
        a, _ = self.ms[0].report([1, 1, 1], self.now)
        self.a1.aggregate([a], self.now, 1)
        _, rej = self.a1.aggregate([a], self.now, 2)
        self.assertEqual(rej[1], "replay/duplicate")
        old, _ = self.ms[1].report([1, 1, 1], self.now - 99999)
        _, rej = self.a1.aggregate([old], self.now, 3)
        self.assertEqual(rej[2], "stale/future timestamp")

    def test_aggregator_tampering_detected(self):
        m1, m2, _ = self.round()
        m1.S = (m1.S + 1) % N
        m1.sig_R, m1.sig_sigma, _ = schnorr_sign(self.a1.sk, self.a1.pk, *m1.body())
        self.assertFalse(self.cc.process(m1, m2).ok)

    def test_cagg_forgery_detected(self):
        m1, m2, _ = self.round()
        m1.C_agg = m1.C_agg + G
        m1.sig_R, m1.sig_sigma, _ = schnorr_sign(self.a1.sk, self.a1.pk, *m1.body())
        self.assertFalse(self.cc.process(m1, m2).ok)

    def test_unsigned_aggregate_rejected(self):
        m1, m2, _ = self.round()
        m1.sig_sigma = (m1.sig_sigma + 1) % N
        self.assertFalse(self.cc.process(m1, m2).ok)

    def test_out_of_range_reading(self):
        with self.assertRaises(ValueError):
            self.ms[0].report([self.mm + 1, 0, 0], self.now)


if __name__ == "__main__":
    unittest.main(verbosity=2)
