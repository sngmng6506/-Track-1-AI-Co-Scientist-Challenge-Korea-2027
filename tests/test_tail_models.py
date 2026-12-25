import unittest
import numpy as np
from src.tail_models import component_logsum, exceedance_upper, pass_probability
class TestTailMath(unittest.TestCase):
    def test_positive_component_sum(self):
        out=component_logsum(np.zeros((2,1)),np.log([2.,3.]),np.zeros((2,1)))
        np.testing.assert_allclose(np.exp(out),5.,rtol=1e-12)
    def test_exact_count_guard(self):
        self.assertLessEqual(exceedance_upper(3,1000),.01)
        self.assertGreater(exceedance_upper(4,1000),.01)
    def test_power_monotonic(self):
        self.assertGreater(pass_probability(.001),pass_probability(.005))
if __name__=='__main__':
    unittest.main()
