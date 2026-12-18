"""Synthetic regression tests for paired_checks.py. No source data required."""
import math
import unittest

if __package__:
    from .paired_checks import direction_checks, positional_checks, score_checks
else:
    from paired_checks import direction_checks, positional_checks, score_checks


class PairedChecks(unittest.TestCase):
    def test_offset_and_rescaling(self):
        result = score_checks([1, 2, 3], [4, 6, 8])
        self.assertAlmostEqual(result["raw_rmse"], math.sqrt(50 / 3))
        self.assertAlmostEqual(result["raw_r2"], -24)
        self.assertEqual(result["oracle_offset"], -4)
        self.assertAlmostEqual(result["oracle_rmse"], math.sqrt(2 / 3))
        self.assertAlmostEqual(result["scaled_rmse"], 0)
        self.assertAlmostEqual(result["scaled_r2"], 1)

    def test_constant_controls(self):
        result = score_checks([1, 2, 3], [2, 2, 2])
        self.assertEqual(result["query_mean_rmse"], result["raw_rmse"])
        self.assertEqual(result["raw_r2"], 0)
        self.assertIsNone(result["scaled_r2"])
        self.assertIsNone(score_checks([0.1] * 3, [1, 2, 3])["raw_r2"])

    def test_direction_ties(self):
        result = direction_checks([-1, 0, 1, 2], [-2, 1, 0, 2])
        self.assertEqual(result["direction_n"], 3)
        self.assertEqual(result["direction_hits"], 2)
        self.assertEqual(result["majority_hits"], 2)
        self.assertEqual(result["decrease_nondecrease_hits"], 4)
        self.assertAlmostEqual(result["model_mae"], 0.75)
        self.assertAlmostEqual(result["zero_change_mae"], 1)
        self.assertIsNone(direction_checks([0], [1])["direction_rate"])

    def test_scale_and_offset_invariance(self):
        args = ([2, 2, 0, 0], [0] * 4, [-1, 1, -2, 0], [0] * 4)
        scales = (1, 2, 3)
        a, b, c, d = positional_checks(*args, relative_scales=scales)
        self.assertEqual(a["pattern"], "opposite_directions")
        self.assertTrue(all(x > 0 for x in a["contrast_by_scale"].values()))
        self.assertEqual(b["positive_breakpoint"], 2)
        self.assertEqual(b["contrast_by_scale"], {1: 1, 2: 0, 3: -1})
        self.assertEqual(c["pattern"], "one_zero")
        self.assertEqual(d["pattern"], "both_zero")
        shifted = [[x + offset for x in v] for v, offset in zip(args, (3, 3, -5, -5))]
        self.assertEqual(positional_checks(*shifted, relative_scales=scales), [a, b, c, d])

    def test_invalid_inputs(self):
        for y, p in [([], []), ([2], [1, 2]), ([math.nan], [0]), ([0], [math.inf])]:
            with self.assertRaises(ValueError):
                score_checks(y, p)
        for scales in [(), (-1,), (0,), (math.inf,)]:
            with self.assertRaises(ValueError):
                positional_checks([0], [0], [0], [0], scales)


if __name__ == "__main__":
    unittest.main()
