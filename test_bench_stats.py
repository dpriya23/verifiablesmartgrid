"""Tests for the statistics used in bench_stats.py (known answers) and an end-to-end smoke run."""
import json, os, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_stats as bs


class Stats(unittest.TestCase):
    def test_holm_known_values(self):
        self.assertEqual([round(p, 10) for p in bs.holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])
        self.assertEqual(bs.holm([0.5]), [0.5])
        self.assertTrue(all(0 <= p <= 1 for p in bs.holm([0.2, 0.9, 1e-9])))

    def test_summarize_known_array(self):
        s = bs.summarize([1, 2, 3, 4, 5])
        self.assertAlmostEqual(s["mean"], 3.0); self.assertAlmostEqual(s["sd"], 2.5 ** 0.5)
        self.assertAlmostEqual(s["median"], 3.0); self.assertAlmostEqual(s["iqr"], 2.0)
        self.assertLess(s["ci_lo"], 3.0); self.assertGreater(s["ci_hi"], 3.0)
        self.assertEqual(bs.summarize([1] * 10 + [100])["outliers"], 1)

    def test_compare_recovers_a_known_effect(self):
        rng = np.random.default_rng(1)
        prop = rng.normal(1.0, 0.05, 400)
        base = prop * 2.0 + rng.normal(0, 0.02, 400)               # baseline ~2x slower, paired noise
        c = bs.compare(base, prop, np.random.default_rng(2), 1000)
        self.assertTrue(48 < c["reduction"] < 52)
        self.assertLess(c["red_lo"], c["reduction"]); self.assertGreater(c["red_hi"], c["reduction"])
        self.assertLess(c["p_t"], 1e-50); self.assertLess(c["p_w"], 1e-20)

    def test_no_effect_is_not_significant(self):
        rng = np.random.default_rng(3)
        a = rng.normal(1.0, 0.05, 300); b = a + rng.normal(0, 0.05, 300)
        c = bs.compare(b, a, np.random.default_rng(4), 1000)
        self.assertGreater(c["p_t"], 0.001); self.assertLess(abs(c["reduction"]), 3)

    def test_formatting(self):
        self.assertEqual(bs.fmt(0.973, 0.012), "0.973 ± 0.012")
        self.assertEqual(bs.fmt(12.34, 3.4), "12.3 ± 3.4")
        self.assertIn("slower", bs.ratio_txt(0.01, 0.009, 0.011))
        self.assertEqual(bs.fmt_p(0.0), "<1e-300")


class Smoke(unittest.TestCase):
    def test_end_to_end_outputs_exist(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(bs.__file__), "bench_stats.py"),
                                "--iters", "12", "--warmup", "2", "--dims", "1,10", "--boot", "500", "--outdir", d],
                               capture_output=True, text=True, timeout=240)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            for f in ("env.json", "table2_primitives.tex", "table3_costs.md", "table_tests.csv",
                      "raw_primitives.csv", "raw_composites.csv", "table_tbp_sensitivity.md",
                      "measured_numbers.tex", "suggested_text.md"):
                self.assertTrue(os.path.exists(os.path.join(d, f)), f)
            t3 = open(os.path.join(d, "table3_costs.md"), encoding="utf-8").read()
            for name in ("Ming", "Zuo (>=)", "[assumed Tbp]"):         # Ming/Zuo timed; assumed pairing flagged
                self.assertIn(name, t3)
            env = json.load(open(os.path.join(d, "env.json"), encoding="utf-8"))
            self.assertFalse(env["pairing_measured"])
            self.assertIn("2048", env["modexp_parameters"]["TexpDUDA"])
            self.assertIn("4096", env["modexp_parameters"]["TexpDUDA"])
            self.assertIn("1024 bits", env["modexp_parameters"]["TexpMDEDA"])
            

    def test_measured_pairing_samples_are_used_and_unflagged(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "pairing_ms.txt")
            open(f, "w").write("\n".join(str(1.0 + 0.01 * i) for i in range(20)) + "\n")
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(bs.__file__), "bench_stats.py"),
                                "--iters", "12", "--warmup", "2", "--dims", "1,10", "--boot", "500", "--tbp-samples", f,
                                "--outdir", d], capture_output=True, text=True, timeout=240)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            self.assertTrue(json.load(open(os.path.join(d, "env.json"), encoding="utf-8"))["pairing_measured"])
            self.assertNotIn("[assumed Tbp]", open(os.path.join(d, "table3_costs.md"), encoding="utf-8").read())

    def test_md_files_are_utf8(self):
        with tempfile.TemporaryDirectory() as d:
            bs.write_table(os.path.join(d, "t"), ["a", "mean ± SD"], [["x", "1 ± 0.1"]])
            self.assertIn("±", open(os.path.join(d, "t.md"), encoding="utf-8").read())
            self.assertIn(r"$\pm$", open(os.path.join(d, "t.tex"), encoding="utf-8").read())

    def test_labels_and_pairing_counts(self):
        self.assertEqual(bs.label("Zuo", "AN", False), "Zuo (>=) [assumed Tbp]")
        self.assertEqual(bs.label("MD-EDA", "SM", False), "MD-EDA")
        self.assertEqual(bs.label("Ming", "CC", True), "Ming (>=)")
        self.assertEqual(bs.pairings_in("Zuo", "CC", 1000), 2002)
        self.assertEqual(bs.pairings_in("MD-EDA", "CC", 1000), 2)

    def test_scheme_op_counts_match_section_8(self):
        self.assertEqual(bs.seq("Ming", "AN", 10), [("Tpm", 2)])
        self.assertEqual(bs.seq("DUDA", "SM", 10), [("TexpDUDA", 2), ("Tpm", 1), ("Th", 1)])
        self.assertEqual(bs.seq("Zuo", "CC", 10, 1000), [("Tbp", 2002)])

    def test_phrase(self):
        self.assertEqual(bs.phrase(100, 99.5)[0], "about the same as")
        self.assertTrue(bs.phrase(100, 50)[0].startswith("50% lower"))
        self.assertTrue(bs.phrase(100, 150)[0].startswith("50% higher"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
