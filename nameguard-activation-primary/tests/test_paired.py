"""Synthetic reference calculations for the paired pilot, with no input files."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_stats import paired_summary


def cells(pairs):
    return {f"cell-{i}": pair for i, pair in enumerate(pairs)}


class PairedTests(unittest.TestCase):
    def test_asymmetric_reference(self):
        # Reference in R for matrix Y of pairs divided by five:
        # v <- apply(Y, 1, var)/2
        # df <- floor(sum(v)^2/sum(v^2))
        # mean(Y) + c(-1,1)*qt(.975,df)*sqrt(sum(v))/20
        # t.test(c(Y))$conf.int
        sample = cells([(-5, 2), (1, 4), (5, -1), (0, 2)] + [(2, 3)] * 16)
        r = paired_summary(sample)
        self.assertEqual((r["n"], r["wins"], r["ties"], r["losses"]), (40, 37, 1, 2))
        self.assertEqual((r["gap"], r["df"], r["df_pooled"]), (0.44, 3, 39))
        self.assertAlmostEqual(r["se"], 0.05338539126015655, places=14)
        self.assertAlmostEqual(r["se_pooled"], 0.04814507989347109, places=14)
        self.assertAlmostEqual(r["ci95"][0], 0.2701038588279896, places=14)
        self.assertAlmostEqual(r["ci95"][1], 0.6098961411720104, places=14)
        self.assertAlmostEqual(r["ci95_pooled"][0], 0.3426173840550316, places=14)
        self.assertAlmostEqual(r["ci95_pooled"][1], 0.5373826159449684, places=14)
        reversed_cells = {k: [b, a] for k, (a, b) in reversed(list(sample.items()))}
        self.assertEqual(r, paired_summary(reversed_cells))
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))

    def test_equal_nonzero_variances(self):
        for k in range(1, 21):
            with self.subTest(k=k):
                r = paired_summary(cells([(0, 1)] * k + [(0, 0)] * (20 - k)))
                self.assertEqual(r["df"], k)
                self.assertLess(r["ci95"][0], r["gap"])
                self.assertGreater(r["ci95"][1], r["gap"])
        r = paired_summary(cells([(0, 5)] * 20))
        self.assertAlmostEqual(r["ci95"][0], 0.2667821966666864, places=14)

    def test_pooled_interval_can_exclude_zero_when_primary_does_not(self):
        r = paired_summary(cells([(1, 1)] * 19 + [(1, -5)]))
        self.assertEqual(r["df"], 1)
        self.assertAlmostEqual(r["ci95"][0], -0.2111861420852408, places=14)
        self.assertAlmostEqual(r["ci95_pooled"][0], 0.1093192723988972, places=14)

    def test_degenerate_variance(self):
        r = paired_summary(cells([(1, 1)] * 10 + [(5, 5)] * 10))
        self.assertIsNone(r["ci95"])
        self.assertIsNone(r["df"])
        self.assertEqual(r["se"], 0)
        self.assertGreater(r["ci95_pooled"][0], 0)
        for x in (-5, 0, 1, 5):
            r = paired_summary(cells([(x, x)] * 20))
            self.assertEqual(r["gap"], x / 5)
            self.assertIsNone(r["ci95"])
            self.assertIsNone(r["ci95_pooled"])

    def test_invalid_design(self):
        for n in (0, 19, 21):
            with self.assertRaises(ValueError):
                paired_summary(cells([(1, 0)] * n))
        for pair in ([0], [0, 1, 2], (6, 0), (0, -6), (True, 1), (0, 1.0), "01", None):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                paired_summary(cells([pair] + [(1, 0)] * 19))


if __name__ == "__main__":
    unittest.main()
