"""Arithmetic unit tests with synthetic positive CP, never device/design evidence."""
import unittest
import numpy as np
from engine import risks_cached,SIG_V
from scipy.special import ndtr
class RiskTests(unittest.TestCase):
    def test_synthetic_positive_arithmetic(self):
        rng=np.random.default_rng(125)
        sh=(4,257)
        # Pure arithmetic stress: independent positive CP not a fitted model.
        # Wide DIBL and K ranges exercise floor/ceiling/saturation branches.
        p={'Vt0':rng.uniform(.001,1.2,sh),'dibl':np.exp(rng.uniform(-7,2,sh)),
           'n':rng.uniform(1.001,3,sh),'K':np.exp(rng.uniform(-14,-2,sh)),
           'Rs':np.exp(rng.uniform(-2,11,sh))}
        ni=np.exp(rng.uniform(-30,-7,sh));diag={};rops=[]
        for cap in np.geomspace(1e-12,1e-2,30):
            ref=risks_cached((ni,p),cap,False)
            v=risks_cached((ni,p),cap,True,diag)
            np.testing.assert_allclose(v,ref,atol=1e-12,rtol=0.)
            rops.append(v)
        self.assertTrue(np.all(np.diff(rops,axis=0)<=1e-12))
        self.assertGreater(diag['both_nodes'],0)
        self.assertGreater(diag['fallback_nodes'],0)
    def test_zero_target_and_impossible_external_voltage(self):
        # first node saturated by sampled pole; second target beyond voltage.
        sh=(1,2)
        p={k:np.full(sh,v)for k,v in {'Vt0':.25,'dibl':.05,'n':1.3,'K':1e-4,'Rs':1e9}.items()}
        ni=np.array([[7e-9,0.]])
        self.assertEqual(float(risks_cached((ni,p),3e-9)[0]),.5)
if __name__=='__main__':unittest.main()
