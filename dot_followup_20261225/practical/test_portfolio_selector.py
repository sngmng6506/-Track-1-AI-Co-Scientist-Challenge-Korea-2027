import unittest
from portfolio_selector import select
def rows(m):
 return [dict(candidate_id=c,scenario_id=s,feasible=v is not None,score_proxy=v if v is not None else 0) for c,values in m.items() for s,v in values.items()]
class TestPortfolio(unittest.TestCase):
 def test_diverse(self):
  r=rows({'a':{'x':90,'y':None},'b':{'x':89,'y':None},'c':{'x':10,'y':80}})
  z=select(r,k=2);self.assertEqual(z['candidate_ids'],['a','c']);self.assertEqual(z['worst_score_exact'],'80')
 def test_mean(self):
  r=rows({'a':{'x':5,'y':7},'b':{'x':5,'y':8}})
  self.assertEqual(select(r,k=1)['candidate_ids'],['b'])
 def test_tie(self):
  r=rows({'b':{'x':3},'a':{'x':3}})
  self.assertEqual(select(r,k=1)['candidate_ids'],['a'])
 def test_missing(self):
  with self.assertRaises(ValueError):select(rows({'a':{'x':3},'b':{'y':3}}),k=1)
 def test_uncovered(self):
  r=rows({'a':{'x':2,'y':None}})
  self.assertEqual(select(r,k=1)['uncovered_scenarios'],['y'])
  with self.assertRaises(ValueError):select(r,k=1,require_all_scenarios=True)
 def test_refuse(self):
  r=rows({'a':{'x':1},'b':{'x':1},'c':{'x':1}})
  with self.assertRaises(ValueError):select(r,k=1,max_portfolios=2)
 def test_invalid(self):
  for v in ('NaN',-1,101):
   with self.assertRaises(ValueError):select(rows({'a':{'x':v}}),k=1)
 def test_up_to(self):
  self.assertEqual(select(rows({'a':{'x':2}}),k=5,up_to=True)['candidate_ids'],['a'])
if __name__=='__main__':unittest.main()
