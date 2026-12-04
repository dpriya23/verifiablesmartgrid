"""Locks in the numbers of the Performance Evaluation section (reviewer comments 4 and 9)."""
import os, re, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def generate(*extra):
    d = tempfile.mkdtemp()
    r = subprocess.run([sys.executable, os.path.join(HERE, "make_eval_tables.py"), "--outdir", d, *extra],
                       capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-600:]
    text = open(os.path.join(d, "numbers.tex")).read()
    return d, dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", text)), text


class Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir, cls.m, cls.text = generate()

    def test_aggregator_635ms_at_na_1000(self):
        m = self.m
        self.assertEqual(m["nA"], "1000")
        self.assertEqual(m["ANperMeter"], "0.635")
        self.assertEqual(m["ANprop"], "635.0")                 # = 1000 * (2*0.31 + 0.004 + 0.01 + 0.001)
        self.assertEqual(m["ANleading"], "620.0")              # the reviewer's 2*n_a*T_pm
        self.assertEqual(m["ANrest"], "15.0")                  # n_a * (T_pa + T_h + T_a)
        self.assertAlmostEqual(float(m["ANleading"]) + float(m["ANrest"]), float(m["ANprop"]))
        self.assertEqual(m["ANpropHundred"], "63.5")

    def test_paper_headline_values(self):
        m = self.m
        self.assertEqual((m["SMProposed"], m["SMMDEDA"], m["SMEEFDA"], m["SMDUDA"]), ("0.973", "1.200", "1.780", "2.080"))
        self.assertEqual((m["ANMDEDA"], m["ANEEFDA"], m["ANDUDA"]), ("4221.0", "11.0", "631.0"))
        self.assertEqual((m["CCProposed"], m["CCMDEDA"], m["CCDUDA"]), ("0.634", "9.310", "2.390"))
        self.assertEqual(m["CCstrictProposed"], "635.6")

    def test_communication_numbers(self):
        m = self.m
        self.assertEqual((m["bitsProp"], m["bitsPropOpt"], m["bitsPerAN"], m["bitsPerANOpt"]), ("3232", "2720", "1616", "1360"))
        self.assertEqual((m["bitsEEFDAnative"], m["bitsDUDAnative"], m["bitsEEFDApacked"], m["bitsDUDApacked"]),
                         ("20480", "46080", "2048", "4608"))
        self.assertEqual((m["bitsZuoEnc"], m["ratioZuoEnc"]), ("2144", "1.51"))

    def test_all_macro_names_are_valid_latex(self):
        for name in re.findall(r"\\newcommand\{\\([^}]*)\}", self.text):
            self.assertRegex(name, r"^[A-Za-z]+$")

    def test_tables_written(self):
        for f in ("comp_numeric", "an_scaling", "comm_table", "an_cc", "latency", "recovery"):
            body = open(os.path.join(self.dir, f + ".tex")).read()
            self.assertIn(r"\begin{tabular}", body); self.assertIn(r"\end{tabular}", body)


class OtherParameters(unittest.TestCase):
    def test_recomputes_for_other_timings_and_cluster_size(self):
        _, m, _ = generate("--Tpm", "0.40", "--na", "500")
        self.assertEqual(m["nA"], "500")
        self.assertEqual(m["ANprop"], "407.5")                 # 500 * (0.8 + 0.004 + 0.01 + 0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
