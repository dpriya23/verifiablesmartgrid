import math, random, time, unittest
from ecc import G, N
from scheme import *
from protocol import Coordinator, Faults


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
        self.data = {m.id: [random.randint(0, self.mm) for _ in range(self.D)] for m in self.ms}
        pairs = [m.report(self.data[m.id], self.now) for m in self.ms]
        self.r1, self.r2 = [a for a, _ in pairs], [b for _, b in pairs]

    def expect(self, ids):
        return [sum(self.data[i][d] for i in ids) for d in range(self.D)]


class Reconcile(Base):
    def test_mismatch_reconciles_to_intersection(self):
        co = Coordinator(self.cc, self.a1, self.a2)
        f = Faults(lose_packets={1: {3}, 2: {5, 6}})          # AN1 misses #3, AN2 misses #5,#6
        out = co.run_epoch(1, self.now, self.r1, self.r2, f)
        inter = [i for i in self.ids if i not in {3, 5, 6}]
        self.assertTrue(out.ok, out.events)
        self.assertEqual(out.result.active_ids, inter)
        self.assertEqual(out.result.sums, self.expect(inter))
        self.assertEqual(out.round_trips, 1)

    def test_resend_is_idempotent(self):
        co = Coordinator(self.cc, self.a1, self.a2)
        out = co.run_epoch(1, self.now, self.r1, self.r2, Faults(drop_msgs={2: 1}))
        self.assertTrue(out.ok); self.assertEqual(out.round_trips, 1)
        self.assertIs(self.a2.resend(1), self.a2._epochs[1]["msg"])   # same cached signed message
        self.assertEqual(out.result.sums, self.expect(self.ids))

    def test_failover_to_standby(self):
        co = Coordinator(self.cc, self.a1, self.a2)
        out = co.run_epoch(1, self.now, self.r1, self.r2, Faults(an_down={2}))
        self.assertTrue(out.ok, out.events)
        self.assertEqual(out.result.sums, self.expect(self.ids))

    def test_no_single_an_decode(self):
        co = Coordinator(self.cc, self.a1, self.a2, standby=False)
        out = co.run_epoch(1, self.now, self.r1, self.r2, Faults(an_down={2}))
        self.assertTrue(out.pending); self.assertFalse(out.ok); self.assertIsNone(out.result)

    def test_repeated_loss_triggers_failover(self):
        co = Coordinator(self.cc, self.a1, self.a2, max_retries=2)
        out = co.run_epoch(1, self.now, self.r1, self.r2, Faults(drop_msgs={1: 10}))
        self.assertTrue(out.ok); self.assertTrue(any("failover" in e for e in out.events))

    def test_pending_when_intersection_too_small(self):
        co = Coordinator(self.cc, self.a1, self.a2, min_active=7)
        out = co.run_epoch(1, self.now, self.r1, self.r2, Faults(lose_packets={1: {1, 2}, 2: {3}}))
        self.assertTrue(out.pending)

    def test_reaggregate_unknown_meter_rejected(self):
        self.a1.aggregate(self.r1[:4], self.now, 1)
        with self.assertRaises(ValueError):
            self.a1.reaggregate(1, [1, 2, 7])


class Optimistic(Base):
    def test_optimistic_then_audit(self):
        co = Coordinator(self.cc, self.a1, self.a2)
        out = co.run_epoch(1, self.now, self.r1, self.r2, optimistic=True)
        self.assertTrue(out.ok); self.assertFalse(out.result.audited)
        m1 = self.a1.resend(1)
        self.assertTrue(self.cc.audit(m1, self.a1.proofs_for(1)).ok)

    def test_audit_catches_forged_proof(self):
        co = Coordinator(self.cc, self.a1, self.a2)
        co.run_epoch(1, self.now, self.r1, self.r2, optimistic=True)
        proofs = self.a1.proofs_for(1)
        proofs[0].C = proofs[0].C + G
        self.assertFalse(self.cc.audit(self.a1.resend(1), proofs).ok)

    def test_single_malicious_an_still_caught_without_proofs(self):
        m1, _ = self.a1.aggregate(self.r1, self.now, 1, with_proofs=False)
        m2, _ = self.a2.aggregate(self.r2, self.now, 1, with_proofs=False)
        m1.S = (m1.S + 1) % N
        m1.sig_R, m1.sig_sigma, _ = schnorr_sign(self.a1.sk, self.a1.pk, *m1.body())
        self.assertFalse(self.cc.process(m1, m2, strict=False).ok)

    def test_strict_requires_proofs(self):
        m1, _ = self.a1.aggregate(self.r1, self.now, 1, with_proofs=False)
        m2, _ = self.a2.aggregate(self.r2, self.now, 1, with_proofs=False)
        self.assertEqual(self.cc.process(m1, m2, strict=True).code, "NO_PROOFS")


class Wire(Base):
    def test_meter_report_sizes(self):
        self.assertEqual(len(self.r1[0].to_wire(True)) * 8, 1616)    # paper's enumeration (4 Zq + 2 G + ID/TS)
        self.assertEqual(len(self.r1[0].to_wire(False)) * 8, 1360)   # without the redundant e

    def test_an_message_sizes(self):
        m, _ = self.a1.aggregate(self.r1, self.now, 1, with_proofs=False)
        self.assertEqual(len(m.to_wire(False)) * 8, 1336 + 8 * math.ceil(self.n / 8))
        m, _ = self.a2.aggregate(self.r2, self.now, 1, with_proofs=True)
        self.assertEqual(len(m.to_wire(True)) * 8, 1336 + 8 * math.ceil(self.n / 8) + 848 * self.n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
