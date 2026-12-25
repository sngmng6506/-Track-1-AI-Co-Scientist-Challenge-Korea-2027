"""Fixed-iid design illustration only; not inference on tuned hidden reference."""
import json
from scipy.stats import binom,beta
n=2000;klo=19;khi=20
ps=[.003,.005,.008,.01,.012,.015,.02]
table=[dict(p=p,cdf19=float(binom.cdf(klo,n,p)),pmf20=float(binom.pmf(khi,n,p)),cdf20=float(binom.cdf(khi,n,p))) for p in ps]
cp={k:dict(lower95=float(beta.ppf(.025,k,n-k+1)),upper95=float(beta.ppf(.975,k+1,n-k)),upper_one_sided95=float(beta.ppf(.95,k+1,n-k))) for k in (19,20)}
band=[float(beta.ppf(.025,20,1981)),float(beta.ppf(.975,21,1980))]
print(json.dumps(dict(scope='illustrative independent fixed-design n=2000 NumPy linear percentile, not tuned hidden reference inference or score',n=n,rank_pair_1based=[1980,1981],weights=[.99,.01],table=table,hypothetical_fixed_design_CP=cp,fixed_design_continuous_95_band=band),indent=2,allow_nan=False))
