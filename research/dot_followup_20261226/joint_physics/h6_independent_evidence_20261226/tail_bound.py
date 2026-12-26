"""Finite-bank confidence bounds for fixed portfolios; no candidate data."""
from scipy.stats import beta
for n in (1000,363):
 print(n,[(m,1-(.05/m)**(1/n)) for m in (1,2,6)])
for target in (.01,.02):
 good=[x for x in range(1000) if beta.ppf(1-.05/6,x+1,1000-x)<=target]
 print('target',target,'maximum failures',max(good))
print('illustrative 20/1000 one-sided',beta.ppf(.95,21,980))
