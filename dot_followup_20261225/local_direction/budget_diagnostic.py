"""Arithmetic only: hypothetical RAW-only iid model-binomial power.
Not a change to original stressed criterion, no new MC or actual authorization.
Use private point estimates only as conditional scenario p values.
"""
import json
from pathlib import Path
from scipy.stats import binom
P=Path(__file__).resolve().parent
x=json.load(open(P/'capacitance_transfer_aggregate.json'))['results'];r=json.load(open(P/'local_raw_cap_aggregate.json'))
out=[]
for j,t in enumerate(x):
 out.append({'method':'single_knob','class':t['class'],'ordinal':j,'conditional_raw_estimate':t['raw_diagnostic']['q4096_base_proposal'][1],'conditional_stressed_estimate':t['stressed']['q4096_base_proposal'][1]})
out.append({'method':'combined_direction','class':'B','ordinal':0,'conditional_raw_estimate':r['independent_Q1024_and_Q4096']['proposal'][1],'conditional_stressed_estimate':json.load(open(P/'local_descent_aggregate.json'))['exact_finalists'][0]['exact_risk_proposal'][-1]})
alpha=.0125;p0=.01
for y in out:
 y['hypothetical_raw_only_power']={}
 for n in (1000,2000,5000,10000,20000):
  k=int(binom.ppf(alpha,n,p0))
  if binom.cdf(k,n,p0)>alpha:k-=1
  assert binom.cdf(k,n,p0)<=alpha and binom.cdf(k+1,n,p0)>alpha
  y['hypothetical_raw_only_power'][str(n)]={'max_exceedances':k,'pass_probability_given_point_p':float(binom.cdf(k,n,y['conditional_raw_estimate']))}
print(json.dumps({'notice':'Hypothetical only; original stressed gate unchanged; QMC p is not truth.','results':out},indent=2,allow_nan=False))
