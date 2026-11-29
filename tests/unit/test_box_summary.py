"""Observed whisker support and fixed unweighted/weighted quartile rules."""
import math
import unittest

import numpy as np

from common.statistics import box_summary


class BoxSummaryTests(unittest.TestCase):
    def test_full_study_two_point_roundoff_keeps_quartiles_and_observed_whiskers(self):
        # Full-study aggregate group 2611: OpinionM9/P/side0, H64, tau32,
        # episode/formation, p=.25; cell a0.1_q0.03, descriptive SbP stratum.
        # Hex preserves the actual binary64 inputs, independently of decimals.
        low = float.fromhex("0x1.1c71c71c71c71p+1")
        middle = float.fromhex("0x1.1c71c71c71c72p+1")
        high = float.fromhex("0x1.1c71c71c71c73p+1")
        result = box_summary([high, low])
        self.assertEqual((result["q1"], result["median"], result["q3"]), (middle,) * 3)
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (low, high))
        self.assertEqual((result["minimum"], result["maximum"], result["n"]), (low, high, 2))

    def test_roundoff_fallback_handles_sign_and_scale_without_tolerance(self):
        low = float.fromhex("0x1.1c71c71c71c71p+1")
        high = float.fromhex("0x1.1c71c71c71c73p+1")
        for sign in (-1, 1):
            for exponent in (-500, 0, 500):
                values = [sign * math.ldexp(value, exponent) for value in (low, high)]
                with self.subTest(sign=sign, exponent=exponent):
                    result = box_summary(values)
                    expected = np.quantile(values, (.25, .5, .75), method="linear")
                    self.assertEqual((result["q1"], result["median"], result["q3"]), tuple(expected))
                    self.assertEqual(result["whisker_low"], min(values))
                    self.assertEqual(result["whisker_high"], max(values))

    def test_two_well_separated_points_retain_type7_quartiles(self):
        result = box_summary([8, 0])
        self.assertEqual((result["q1"], result["median"], result["q3"]), (2., 4., 6.))
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (0., 8.))

    def test_real_zero_iqr_keeps_outliers_outside_whiskers(self):
        for outlier in (100., float(np.nextafter(0., 1.))):
            with self.subTest(outlier=outlier):
                result = box_summary([0., 0., 0., 0., outlier])
                self.assertEqual((result["q1"], result["median"], result["q3"]), (0.,) * 3)
                self.assertEqual((result["whisker_low"], result["whisker_high"]), (0., 0.))
                self.assertEqual(result["maximum"], outlier)

    def test_weighted_empirical_left_quantiles_are_observed_and_can_differ_from_type7(self):
        result = box_summary([0, 8], weights=[1, 1])
        self.assertEqual((result["q1"], result["median"], result["q3"]), (0., 0., 8.))
        self.assertEqual(result["mean"], 4.)
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (0., 8.))

    def test_extreme_weight_imbalance_does_not_expand_zero_iqr_whiskers(self):
        low = float.fromhex("0x1.1c71c71c71c71p+1")
        high = float.fromhex("0x1.1c71c71c71c73p+1")
        result = box_summary([low, high], weights=[1e300, 1e-300])
        self.assertEqual((result["q1"], result["median"], result["q3"]), (low,) * 3)
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (low, low))
        self.assertEqual(result["maximum"], high)

    def test_duplicate_and_zero_weight_values_keep_supported_sample_size(self):
        result = box_summary([5, 5, 100], weights=[2, 3, 0])
        self.assertEqual(result["n"], 2)
        self.assertEqual((result["minimum"], result["maximum"]), (5., 5.))
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (5., 5.))

    def test_single_point_and_empty_support_remain_well_defined(self):
        result = box_summary([7])
        self.assertEqual((result["mean"], result["q1"], result["median"], result["q3"]), (7.,) * 4)
        self.assertEqual((result["whisker_low"], result["whisker_high"]), (7., 7.))
        for values, weights in (([], None), ([], []), ([1, 2], [0, 0])):
            with self.subTest(values=values, weights=weights):
                result = box_summary(values, weights)
                self.assertEqual(result["n"], 0)
                self.assertTrue(all(value is None for key, value in result.items() if key != "n"))

    def test_invalid_values_and_weights_are_rejected(self):
        cases = (([math.nan], None), ([math.inf], None), ([[1]], None),
                 ([1], [-1]), ([1], [math.inf]), ([1], [1, 2]))
        for values, weights in cases:
            with self.subTest(values=values, weights=weights), self.assertRaises(ValueError):
                box_summary(values, weights)


if __name__ == "__main__":
    unittest.main()
