"""Plumbing test for measure_pairing.py (the py_ecc call itself is not exercised here)."""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_pairing as mp


class Pairing(unittest.TestCase):
    def test_timed_samples(self):
        xs = mp.timed_samples(lambda: sum(range(2000)), 30, 3)
        self.assertEqual(len(xs), 30); self.assertTrue(all(x > 0 for x in xs))

    def test_refuses_pure_python_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "p.txt")
            self.assertEqual(mp.main(["--out", out]), 2)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
