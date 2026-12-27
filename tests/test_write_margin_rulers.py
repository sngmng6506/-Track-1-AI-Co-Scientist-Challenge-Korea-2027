import unittest
import numpy as np
from scipy.stats import norm
from src.write_margin_rulers import ekv_current, random_cells, sigma_level, write_margins


class TestWriteMarginRulers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vt, cls.beta = random_cells(120_000, seed=7, sigma_vt=0.030)
        cls.inside, cls.bit_line = write_margins(cls.vt, cls.beta)

    def test_same_failures_sample_by_sample(self):
        np.testing.assert_array_equal(self.inside < 0, self.bit_line < 0)
        self.assertGreater(int((self.inside < 0).sum()), 50)

    def test_bit_line_reads_the_counted_level(self):
        counted = -norm.ppf((self.inside < 0).mean())
        self.assertLess(abs(sigma_level(self.bit_line) - counted), 0.3)
        self.assertGreater(sigma_level(self.inside) - counted, 2.0)

    def test_bit_line_shift_is_constant_and_node_shift_is_not(self):
        shift = np.linspace(0, 0.12, 25)
        vt = np.tile(np.array([[0.35], [0.35], [0.35], [0.35]]), (1, shift.size))
        vt[0] += shift
        inside, bit_line = write_margins(vt, np.tile(np.array([[2.4], [1.0], [2.0], [1.0]]), (1, shift.size)))
        slope = lambda y: -np.diff(y) / np.diff(shift)
        self.assertLess(slope(bit_line).max() / slope(bit_line).min(), 1.15)
        self.assertGreater(slope(inside).max() / slope(inside).min(), 3.0)

    def test_current_is_zero_without_drain_bias_and_symmetric(self):
        self.assertEqual(float(ekv_current(1.0, 0.35, 1.25, 0.65, 0.2, 0.2)), 0.0)
        a, b = ekv_current(1.0, 0.35, 1.25, 0.65, 0.3, 0.1), ekv_current(1.0, 0.35, 1.25, 0.65, 0.1, 0.3)
        self.assertAlmostEqual(float(a), -float(b), places=15)


if __name__ == "__main__":
    unittest.main()
