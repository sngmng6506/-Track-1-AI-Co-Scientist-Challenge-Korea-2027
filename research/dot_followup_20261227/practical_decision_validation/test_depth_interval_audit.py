import itertools,random,unittest
from fractions import Fraction as F
from decimal import Decimal
from depth_interval_audit import conditional_delay_intervals,audit_depth_intervals
class TestIntervals(unittest.TestCase):
    def test_exact_error_propagation(self):
        b=conditional_delay_intervals([100,80],[".01",0],".02")
        self.assertEqual(b,((F(100)*99/102,F(100)*101/98),(F(80)*100/102,F(80)*100/98)))
        for cf,nf,pf in itertools.product([F(99,100),F(101,100)],[F(98,100),F(102,100)],[F(98,100),F(102,100)]):
            actual=100*cf*(F(1,3)/nf+F(2,3)/pf)
            self.assertLessEqual(b[0][0],actual);self.assertLessEqual(actual,b[0][1])
    def test_single_depth_not_self_competitor(self):
        r=audit_depth_intervals([1],[(1,900)],regret_limit=0)
        self.assertEqual(r["selected_worst_regret"],0)
        self.assertEqual(r["box_guaranteed_minimizers"],(0,));self.assertTrue(r["within_limit_conditionally"])
    def test_nonstrict_tie(self):
        r=audit_depth_intervals([9,10],[(10,11),(9,10)])
        self.assertEqual(r["point_choice"],0);self.assertEqual(r["minimax_choice"],1)
        self.assertEqual(r["box_guaranteed_minimizers"],(1,));self.assertEqual(r["box_possible_minimizers"],(0,1))
        self.assertEqual(r["strictly_dominates"],((),()));self.assertEqual(r["weakly_dominates"],((),(0,)))
        self.assertEqual(r["worst_regret_by_index"],(F(2,9),F(0)))
    def test_strict(self):
        r=audit_depth_intervals([1,4],[(1,2),(3,4)],selected=1)
        self.assertEqual(r["strictly_dominates"],((1,),()))
        self.assertEqual(r["box_possible_minimizers"],(0,));self.assertEqual(r["selected_worst_regret"],3)
    def test_all_tied(self):
        r=audit_depth_intervals([2,2],[(2,2),(2,2)],regret_limit="0")
        self.assertEqual(r["minimax_choice"],0);self.assertEqual(r["box_guaranteed_minimizers"],(0,1))
        self.assertTrue(r["within_limit_conditionally"])
    def test_limit_exact(self):
        r=audit_depth_intervals([1000,1000],[(1000,1003),(1000,1000)],regret_limit=".003")
        self.assertEqual(r["selected_worst_regret"],F(3,1000));self.assertTrue(r["within_limit_conditionally"])
        self.assertFalse(audit_depth_intervals([1000,1000],[(1000,1003),(1000,1000)],regret_limit=".002999999999")["within_limit_conditionally"])
    def test_heterogeneous_bounds(self):
        b=conditional_delay_intervals([1,2],0,[".1",".8"])
        self.assertEqual(b,((F(10,11),F(10,9)),(F(10,9),F(10,1))))
        r=audit_depth_intervals([1,2],b)
        self.assertEqual(r["selected_worst_regret"],0)
        self.assertEqual(r["weakly_dominates"],((1,),()))
    def test_binary_float_decimal_documented(self):
        b=conditional_delay_intervals([Decimal("1.2")],0,"0.1")
        self.assertEqual(b,((F(12,11),F(4,3)),))
        b=conditional_delay_intervals([1.2],0,0)
        self.assertEqual(b,((F(1.2),F(1.2)),))
    def test_invalid_inputs(self):
        for pred,ce,ie in [([],0,0),([0],0,0),([float("nan")],0,0),([float("inf")],0,0),([True],0,0),([1],-1,0),([1],1,0),([1],0,1),([1,2],[0],0),([1],False,0),([1],".",0)]:
            with self.subTest(pred=pred,ce=ce,ie=ie),self.assertRaises(ValueError):conditional_delay_intervals(pred,ce,ie)
        for pred,box,kw in [([1],[],{}),([1],[(1,2),(1,2)],{}),([1],[(0,1)],{}),([1],[(2,1)],{}),([1],[(1,float("inf"))],{}),([1],[(1,)],{}),([1],[(1,2)],{"selected":True}),([1],[(1,2)],{"selected":1}),([1],[(1,2)],{"regret_limit":-1})]:
            with self.subTest(pred=pred,box=box,kw=kw),self.assertRaises(ValueError):audit_depth_intervals(pred,box,**kw)
    def test_exhaustive_box_oracle(self):
        rg=random.Random(1401)
        for _ in range(160):
            n=rg.randrange(1,7);box=tuple((F(a),F(a+b))for a,b in ((rg.randrange(1,20),rg.randrange(0,10))for _ in range(n)))
            pred=[(a+b)/2 for a,b in box];corners=list(itertools.product(*box))
            worst=tuple(max(z[k]/min(z)-1 for z in corners)for k in range(n))
            guaranteed=tuple(k for k in range(n)if all(z[k]==min(z)for z in corners))
            possible=tuple(k for k in range(n)if any(z[k]==min(z)for z in corners))
            strict=tuple(tuple(j for j in range(n)if j!=k and all(z[k]<z[j]for z in corners))for k in range(n))
            weak=tuple(tuple(j for j in range(n)if j!=k and all(z[k]<=z[j]for z in corners))for k in range(n))
            r=audit_depth_intervals(pred,box)
            self.assertEqual(r["worst_regret_by_index"],worst)
            self.assertEqual(r["box_guaranteed_minimizers"],guaranteed)
            self.assertEqual(r["box_possible_minimizers"],possible)
            self.assertEqual(r["strictly_dominates"],strict)
            self.assertEqual(r["weakly_dominates"],weak)
            self.assertEqual(r["minimax_choice"],min(range(n),key=lambda k:(worst[k],k)))
if __name__=="__main__":unittest.main(verbosity=2)
