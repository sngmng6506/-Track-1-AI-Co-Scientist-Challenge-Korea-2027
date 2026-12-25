import unittest,random,math
from portfolio_selector import select
from portfolio_selector_scalable import select_scalable
def rows(matrix):return [dict(candidate_id=c,scenario_id=s,feasible=v is not None,score_proxy=v if v is not None else 0) for c,values in matrix.items() for s,v in values.items()]
KEYS=("candidate_ids","worst_score_exact","mean_score_exact","scenario_scores_exact","uncovered_scenarios")
class TestScalable(unittest.TestCase):
    def test_random_agreement(self):
        rng=random.Random(202712)
        for case in range(80):
            n=rng.randint(1,9);m=rng.randint(1,6);k=rng.randint(1,n+2)
            d={f"c{i:02}":{f"s{j}":rng.choice([None,0,0,1,2,3,8,10]) for j in range(m)} for i in range(n)}
            rr=rows(d);rng.shuffle(rr)
            for strict in (False,True):
                for upto in (False,True):
                    try:ref=select(rr,k=k,up_to=upto,require_all_scenarios=strict)
                    except ValueError:
                        with self.assertRaises(ValueError):select_scalable(rr,k=k,up_to=upto,require_all_scenarios=strict)
                        continue
                    for witness in (True,False):
                        got=select_scalable(rr,k=k,up_to=upto,require_all_scenarios=strict,use_witness=witness)
                        self.assertEqual([got[x] for x in KEYS],[ref[x] for x in KEYS])
    def test_zero_feasibility_lex(self):
        rr=rows({"a":{"x":None,"y":0},"b":{"x":0,"y":None},"c":{"x":0,"y":0}})
        self.assertEqual(select_scalable(rr,k=1)["candidate_ids"],["a"])
        self.assertEqual(select_scalable(rr,k=1)["uncovered_scenarios"],["x"])
        self.assertEqual(select_scalable(rr,k=1,require_all_scenarios=True)["candidate_ids"],["c"])
        self.assertEqual(select_scalable(rr,k=2,up_to=True,require_all_scenarios=True)["candidate_ids"],["a","b"])
    def test_duplicate_padding_and_exact(self):
        d={f"c{i:02}":{"s":5} for i in range(40)};z=select_scalable(rows(d),k=5)
        self.assertEqual(z["retained_candidates"],5);self.assertEqual(z["candidate_ids"],[f"c{i:02}" for i in range(5)])
        self.assertEqual(select_scalable(rows(d),k=5,up_to=True)["candidate_ids"],["c00"])
    def test_huge_upper_witness(self):
        d={f"c{i:03}":{f"s{j}":(100 if i==j else (i*13+j)%98) for j in range(4)} for i in range(200)}
        z=select_scalable(rows(d),k=5,require_all_scenarios=True)
        self.assertEqual(z["method"],"COMPONENTWISE_GLOBAL_UPPER_WITNESS");self.assertEqual(z["candidate_ids"],[f"c{i:03}" for i in range(5)])
        self.assertEqual(z["worst_score_exact"],"100");self.assertLess(z["dp_transitions"],20000);self.assertGreater(math.comb(200,5),200000)
    def test_huge_no_witness_compressed(self):
        d={f"c{i:03}":{f"s{j}":(100 if i%7==j else 20) for j in range(7)} for i in range(140)}
        z=select_scalable(rows(d),k=5)
        self.assertEqual(z["method"],"EXACT_MAXIMA_STATE_DP");self.assertEqual(z["retained_candidates"],35)
        self.assertEqual(z["candidate_ids"],[f"c{i:03}" for i in range(5)]);self.assertEqual(z["worst_score_exact"],"20");self.assertEqual(z["mean_score_exact"],"540/7")
    def test_refusal(self):
        rr=rows({f"c{i}":{f"s{j}":100 if i==j else 0 for j in range(6)} for i in range(6)})
        with self.assertRaisesRegex(ValueError,"DP refused"):select_scalable(rr,k=2,max_states=1)
        with self.assertRaisesRegex(ValueError,"DP refused"):select_scalable(rr,k=2,max_transitions=1)
        with self.assertRaises(ValueError):select_scalable(rows({"a":{"x":1},"b":{"y":2}}),k=1)
if __name__=="__main__":unittest.main()
