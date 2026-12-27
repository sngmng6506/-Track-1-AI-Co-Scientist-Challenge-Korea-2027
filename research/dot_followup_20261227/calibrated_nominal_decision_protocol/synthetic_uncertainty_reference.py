"""Synthetic arithmetic checks only: kernel leverage, one-sided calibration, joint maximum residual."""
import math
import numpy as np
from scipy.linalg import cholesky,solve_triangular
rng=np.random.default_rng(29)
x=rng.normal(size=(20,3));q=rng.normal(size=(4,3));w=np.array([.8,1.2,1.])
def rbf(a,b):return np.exp(-np.sum(((a[:,None,:]-b[None,:,:])*w)**2,axis=2)/2)
A=rbf(x,x)+.001*np.eye(len(x));C=rbf(q,x)
L=cholesky(A,lower=True);V=1-(solve_triangular(L,C.T,lower=True)**2).sum(axis=0)
V2=1-np.sum(C*np.linalg.solve(A,C.T).T,axis=1)
assert np.allclose(V,V2,rtol=0,atol=1e-12) and np.all((V>=0)&(V<=1))
def upper_quantile(scores,alpha):
 n=len(scores);k=math.ceil((n+1)*(1-alpha))
 return np.inf if k>n else max(0,float(np.partition(scores,k-1)[k-1]))
s=np.arange(1.,121);assert upper_quantile(s,.05)==115 and upper_quantile(s,.01)==120
assert np.isinf(upper_quantile(s,.01/3))
# Signed error order: upper, lower, upper; correct joint event equals max normalized score.
pred=rng.normal(size=(120,3));truth=pred+rng.normal(size=(120,3));scale=np.exp(rng.normal(size=(120,3)))
signed=(truth-pred)*np.array([1,-1,1]);joint=(signed/scale).max(axis=1);cut=upper_quantile(joint,.05)
assert np.array_equal(joint<=cut,np.all(signed<=cut*scale,axis=1))
print('synthetic leverage rank/joint-event checks PASS')
