"""Static recomputation of public H8 aggregate counts. No simulation."""
from scipy.stats import beta,norm
import json
from pathlib import Path
r=json.loads((Path(__file__).parent/'count_bounds.json').read_text())
for x in r['counts']:
 k,n=x['k'],x['n']
 lo=0 if k==0 else beta.ppf(.025,k,n-k+1)
 hi=beta.ppf(.975,k+1,n-k) if k<n else 1
 up=beta.ppf(.95,k+1,n-k) if k<n else 1
 for a,b in [(lo,x['lo']),(hi,x['hi']),(up,x['upper95'])]:assert abs(a-b)<1e-10
 print(x['label'], k/n,lo,hi,up)
print('near-score equivalent gaussian sigma',norm.isf(329/30_000_000))
print('direct count ratio',(329/30_000_000)/(25/80_000_000))
print('zero_of_2000_upper',1-.05**(1/2000))
print('Cantelli upper',1/37)
