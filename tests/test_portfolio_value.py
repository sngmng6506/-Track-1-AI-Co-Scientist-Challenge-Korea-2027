import itertools
import unittest

import numpy as np

from src.portfolio_value import expected_best, select_portfolio, slot_worth


class TestPortfolioValue(unittest.TestCase):
    def test_failing_design_does_not_lower_the_others(self):
        passes = np.array([[True, True], [True, False]])
        self.assertEqual(expected_best([1.0, 3.0], passes), (2.0, 1.0))
        self.assertEqual(expected_best([1.0, 3.0], passes, members=[0]), (1.0, 1.0))

    def test_no_passing_design_scores_zero(self):
        self.assertEqual(expected_best([5.0], np.array([[False]])), (0.0, 0.0))

    def test_weights_are_normalised(self):
        passes = np.array([[True], [False]])
        self.assertAlmostEqual(expected_best([2.0], passes, weights=[3.0, 1.0])[0], 1.5)

    def test_duplicate_slot_is_worth_nothing(self):
        passes = np.array([[True, True, True], [True, True, False]])
        worth = slot_worth([1.0, 1.0, 2.0], passes, [0, 1, 2])
        self.assertEqual((worth[0], worth[1]), (0.0, 0.0))
        self.assertAlmostEqual(worth[2], 0.5)

    def test_search_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for trial in range(25):
            passes = rng.random((40, 9)) < rng.random(9)
            # Alternate between fixed values and values that differ by scenario.
            values = rng.random(9) if trial % 2 else rng.random((40, 9))
            weights = rng.random(40)
            required = [] if trial % 3 else [int(rng.integers(9))]
            exact = max(
                expected_best(values, passes, c, weights)[0]
                for c in itertools.combinations(range(9), 4) if set(required) <= set(c)
            )
            members, value = select_portfolio(values, passes, 4, weights, required)
            self.assertAlmostEqual(value, exact, places=10)
            self.assertAlmostEqual(expected_best(values, passes, members, weights)[0], exact, places=10)
            self.assertEqual(len(members), 4)
            self.assertLessEqual(set(required), set(members))

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            expected_best([1.0], np.array([[1.0]]))
        with self.assertRaises(ValueError):
            expected_best([-1.0], np.array([[True]]))
        with self.assertRaises(ValueError):
            select_portfolio([1.0], np.array([[True]]), 2)


if __name__ == "__main__":
    unittest.main()
