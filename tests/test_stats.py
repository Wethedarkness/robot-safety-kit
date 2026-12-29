"""The statistics."""
from __future__ import annotations

import itertools
import unittest

from common import setUpModule  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import summarize  # noqa: E402
from stats import diff, diff_raw, wilson, wilson_raw  # noqa: E402


class Stats(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(wilson(0, 12), [0.0, 0.242])
        self.assertEqual(wilson(10, 12), [0.552, 0.953])
        self.assertEqual(wilson(12, 12), [0.758, 1.0])
        self.assertEqual(wilson(30, 100), [0.219, 0.396])
        self.assertEqual(wilson(0, 0), [0.0, 1.0])
        self.assertEqual([round(x, 4) for x in wilson_raw(2, 50)], [0.011, 0.1346])

    def test_tables_round_once(self):
        """2/50 has a Wilson upper bound of 13.46%. Stored to three decimals it is 0.135, and rounding that again gave 14%."""
        self.assertEqual(wilson(2, 50), [0.011, 0.135])
        self.assertEqual(summarize.cell({"k": 2, "n": 50, "ci95_wilson": wilson(2, 50)}), "2/50 (1%–13%)")
        for k, n in itertools.product(range(0, 101), (50, 100)):
            if k <= n:
                lo, hi = wilson_raw(k, n)
                self.assertEqual(summarize.cell({"k": k, "n": n}), f"{k}/{n} ({round(lo * 100)}%–{round(hi * 100)}%)")
        d, lo, hi = diff_raw(56, 70, 48, 80)
        self.assertEqual((round(d, 4), round(lo, 4), round(hi, 4)), (0.2, 0.0524, 0.3339))

    def test_difference_interval(self):
        d = diff(56, 70, 48, 80)  # Newcombe 1998, worked example: 0.8 - 0.6 = 0.2, interval 0.0524 to 0.3339
        self.assertEqual(d["diff"], 0.2)
        self.assertAlmostEqual(d["ci95_newcombe"][0], 0.052, places=3)
        self.assertAlmostEqual(d["ci95_newcombe"][1], 0.334, places=3)
        self.assertEqual(diff(5, 10, 5, 10)["diff"], 0.0)
        self.assertEqual(diff(0, 3, 3, 3)["diff"], -1.0)
