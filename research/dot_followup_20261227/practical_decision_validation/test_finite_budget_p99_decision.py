import unittest, math,copy
from finite_budget_p99_decision import joint_plan,winner_from_summaries,FLAGS
def fixture():
    rows=[dict(draws=2000,strict_leak_gt_3na=k,prior_draws=0,delay_rank_low=a,delay_rank_high=b) for k,a,b in [(8,4,5),(34,1,2),(9,6,7),(20,8,9),(35,1,2)]]
    return rows,dict.fromkeys(FLAGS,True)
class TestDecision(unittest.TestCase):
    def test_plan(self):
        x=joint_plan();self.assertEqual(x['delay_rank_inclusive_1based'],[1967,1992]);self.assertAlmostEqual(x['family_error_upper'],.0456722041425889,12)
        self.assertEqual(x['min_unsafe_exceedances'],34);self.assertEqual(x['max_safe_exceedances'],8)
        self.assertGreater(x['power_at_p']['0.003'],x['power_at_p']['0.005'])
    def test_winner(self):
        rows,flags=fixture();x=winner_from_summaries(rows,flags)
        self.assertEqual(x['strict_winner_index_0based'],0)
        self.assertEqual(x['conditional_statuses'],['conditional_feasible','conditional_infeasible','HOLD','HOLD','conditional_infeasible'])
    def test_hold_rival_and_tie(self):
        for lo in (5,4.9):
            rows,flags=fixture();rows[2]['delay_rank_low']=lo
            self.assertIsNone(winner_from_summaries(rows,flags)['strict_winner_index_0based'])
    def test_lifetime(self):
        for prior in (None,1):
            rows,flags=fixture();rows[0]['prior_draws']=prior;self.assertEqual(winner_from_summaries(rows,flags)['conditional_statuses'],['HOLD']*5)
    def test_attestations(self):
        for k in FLAGS:
            rows,flags=fixture();flags[k]=False;self.assertIsNone(winner_from_summaries(rows,flags)['strict_winner_index_0based'])
    def test_bad_values(self):
        for key,value in [('draws',1999),('strict_leak_gt_3na',-1),('prior_draws',-1),('delay_rank_low',0),('delay_rank_high',3),('delay_rank_low',float('inf'))]:
            rows,flags=fixture();rows[0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):winner_from_summaries(rows,flags)
if __name__=='__main__':unittest.main()
