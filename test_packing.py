"""Compatibility of Horner packing with arithmetic modulo q (Lemma 1 of the paper).

Condition:  x_base >= n_max*m_max + 1   (no carry between dimensions)
            x_base**D <= q              (aggregate never wraps around modulo q)
"""
import time, unittest
from dataclasses import replace

from ecc import G, N
from scheme import *


def run_epoch(p, n, readings):
    """Full protocol with n meters, all reporting `readings`; returns CC result."""
    ms = [SmartMeter(i + 1, p) for i in range(n)]
    ids = [m.id for m in ms]; pks = {m.id: m.pk for m in ms}
    a1, a2 = AggregatorNode(1, p, pks, ids), AggregatorNode(2, p, pks, ids)
    cc = ControlCenter(p, pks, {1: a1.pk, 2: a2.pk}, ids)
    now = int(time.time())
    pairs = [m.report(readings, now) for m in ms]
    m1, _ = a1.aggregate([a for a, _ in pairs], now, 1); m2, _ = a2.aggregate([b for _, b in pairs], now, 1)
    return cc.process(m1, m2)


class Compatibility(unittest.TestCase):
    def test_worst_case_at_capacity_is_exact(self):
        """All n meters report m_max in every dimension, with D at the maximum for a 256-bit q."""
        n, m_max = 8, 10 ** 6
        D = max_dimensions(n, m_max)
        p = setup(D, n, m_max)
        self.assertLessEqual(p.xbase ** D, N)                         # x^D <= q
        self.assertGreater(p.xbase ** (D + 1), N)                     # and D is maximal
        res = run_epoch(p, n, [m_max] * D)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.sums, [n * m_max] * D)

    def test_individual_packed_values_never_reduced(self):
        n, m_max = 1000, 10 ** 6
        D = max_dimensions(n, m_max)
        x = 1 << packing_bits(n, m_max)
        M = pack([m_max] * D, x)
        self.assertLess(M, N)                                          # M_i mod q == M_i
        self.assertLess(n * m_max * sum(x ** d for d in range(D)), N)  # exact bound on the aggregate

    def test_exact_bound_and_simple_sufficient_bound(self):
        n, m_max = 1000, 10 ** 6
        for x in (n * m_max + 1, 1 << packing_bits(n, m_max)):
            for D in (1, 2, 4, 8):
                exact = n * m_max * (x ** D - 1) // (x - 1)             # max aggregate
                self.assertLess(exact, x ** D)                          # hence x^D <= q suffices
                lead = n * m_max * x ** (D - 1)                         # reviewer's expression: leading term only
                (self.assertEqual if D == 1 else self.assertGreater)(exact, lead)

    def test_beyond_capacity_wraps_and_extraction_fails(self):
        """The reviewer's concern, made concrete: D too large for q => wrong digits."""
        n, m_max = 8, 10 ** 6
        D = max_dimensions(n, m_max) + 1
        p = setup(max_dimensions(n, m_max), n, m_max)
        bad = replace(p, D=D)                                           # bypass the capacity check on purpose
        self.assertGreater(bad.xbase ** D, N)
        res = run_epoch(bad, n, [m_max] * D)
        self.assertNotEqual(res.sums, [n * m_max] * D)                  # silent corruption without the check

    def test_setup_rejects_beyond_capacity(self):
        with self.assertRaises(ValueError) as cm:
            setup(max_dimensions(1000, 10 ** 6) + 1, 1000, 10 ** 6)
        self.assertIn("at most D=8", str(cm.exception))

    def test_reviewer_example_violates_carry_free_condition(self):
        """n=1000, m_max=1e6, D=10, x_base=1e6: n*m_max*x^(D-1) < q, but x_base <= n*m_max => carries."""
        n, m_max, D, x = 1000, 10 ** 6, 10, 10 ** 6
        self.assertLess(n * m_max * x ** (D - 1), N)                    # the reviewer's check passes ...
        self.assertLessEqual(x, n * m_max)                              # ... but x_base > n*m_max fails
        agg = [n * m_max] + [0] * (D - 1)                               # all meters at m_max in dimension 0
        total = sum(a * x ** d for d, a in enumerate(agg))
        self.assertNotEqual([(total // x ** d) % x for d in range(D)], agg)   # digits corrupted by carries
        self.assertEqual(max_dimensions(n, m_max), 8)                   # valid choice: D <= 8 on a 256-bit q

    def test_larger_curve_fits_ten_dimensions(self):
        q384 = (1 << 383) + 1                                           # any q with floor(log2 q) = 383
        self.assertGreaterEqual(max_dimensions(1000, 10 ** 6, q384), 10)

    def test_fault_tolerance_subsets_fit_too(self):
        n, m_max = 8, 10 ** 6
        D = max_dimensions(n, m_max)
        res = run_epoch(setup(D, n, m_max), 5, [m_max] * D)             # only 5 of n_max=8 meters active
        self.assertEqual(res.sums, [5 * m_max] * D)


if __name__ == "__main__":
    unittest.main(verbosity=2)
