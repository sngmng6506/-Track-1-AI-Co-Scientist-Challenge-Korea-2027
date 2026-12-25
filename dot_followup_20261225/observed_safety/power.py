"""Exact binomial power and optional prelocked futility; no actual samples."""
import json,math
import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq
P0=.01;N1=1000;N2=2000;PS=np.array([.002,.004,.006,.008,.009,.01])
def cutoff(n,a):
    k=int(binom.ppf(a,n,P0));k-=int(binom.cdf(k,n,P0)>a+1e-15)
    assert binom.cdf(k,n,P0)<=a+1e-15 and binom.cdf(k+1,n,P0)>a+1e-15
    return k
def fixed(n,a,p):return float(binom.cdf(cutoff(n,a),n,p))
def two(c1,c2,p):
    j=np.arange(c1+1,max(c1,c2)+1)
    return float(binom.cdf(c1,N1,p)+np.sum(binom.pmf(j,N1,p)*binom.cdf(c2-j,N2-N1,p)))
def finalcut(a,c1):
    k=cutoff(N2,a)
    while k>=0 and two(c1,k,P0)>a+1e-15:k-=1
    assert two(c1,k,P0)<=a+1e-15 and two(c1,k+1,P0)>a+1e-15
    return k
def maxp(fun,w):return float(brentq(lambda p:fun(p)-w,0,P0))
def expected_fixed_futility(n,c,p):
    # Continue until the (c+1)th exceedance or the original fixed horizon.
    # E[T] = sum_{t=0}^{n-1} P(Bin(t,p) <= c).
    return float(binom.cdf(c,np.arange(n),p).sum())
def main():
    out={}
    for M in [1,4,5]:
        a=.05/M;c1=cutoff(N1,a/2);c2=finalcut(a,c1);fp=lambda p:fixed(N2,a,p);sf=lambda p:two(c1,c2,p)
        EN=lambda p:float(N1+(N2-N1)*max(0.,binom.cdf(c2,N1,p)-binom.cdf(c1,N1,p)))
        k=cutoff(N2,a)
        out[M]={'alpha':a,'fixed_cutoffs':{n:cutoff(n,a) for n in (400,1000,2000)},'min_n_zero':math.ceil(math.log(a)/math.log1p(-P0)),
          'fixed':{'size':fp(P0),'powers':[fp(p) for p in PS],'p80':maxp(fp,.8),'p90':maxp(fp,.9),
                   'expected_n_fixed_futility':[expected_fixed_futility(N2,k,p) for p in PS]},
          'sequential':{'cutoffs':[c1,c2],'size':sf(P0),'powers':[sf(p) for p in PS],'expected_n_with_futility':[EN(p) for p in PS],'p80':maxp(sf,.8),'p90':maxp(sf,.9)}}
    print(json.dumps({'p_scenarios':PS.tolist(),'results':out,'scope':'hypothetical independent true-p binomial; no MC, no adoption'},indent=2,allow_nan=False))
if __name__=='__main__':main()
