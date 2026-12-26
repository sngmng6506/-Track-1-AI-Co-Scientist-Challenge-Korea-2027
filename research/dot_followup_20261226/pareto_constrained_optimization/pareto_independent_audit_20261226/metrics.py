"""Independent exact Pareto/HV arithmetic; no simulator or raw data output.
Input p is a matrix of nonnegative benefits relative to a common zero reference.
All coordinates are maximized; raw-feasibility filtering is caller's responsibility.
"""
import numpy as np


def nondominated(p):
    p=np.asarray(p,float)
    assert p.ndim==2 and np.isfinite(p).all(), 'invalid benefit vectors'
    if len(p)==0: return np.ones(0,bool)
    ge=(p[:,None,:]>=p[None,:,:]).all(axis=2)
    gt=(p[:,None,:]>p[None,:,:]).any(axis=2)
    return ~(ge&gt).any(axis=0)


def hypervolume(p):
    """Exact union of zero-anchored boxes via first-coordinate slice integration."""
    p=np.asarray(p,float)
    assert p.ndim==2 and np.isfinite(p).all() and (p>=0).all()
    if not len(p): return 0.
    if p.shape[1]==1: return float(p.max())
    p=p[(p>0).all(1)]
    if not len(p): return 0.
    p=np.unique(p[nondominated(p)],axis=0)
    z=np.unique(np.r_[0.,p[:,0]])
    return sum((hi-lo)*hypervolume(p[p[:,0]>=hi,1:]) for lo,hi in zip(z[:-1],z[1:]))


def selftest():
    from itertools import combinations
    rng=np.random.default_rng(202612261404)
    for dim in range(1,5):
        for n in range(1,8):
            for j in range(8):
                p=rng.random((n,dim))
                if j==0:p[-1]=0
                if j==1:p[-1]=p[0]
                ref=0.
                for k in range(1,n+1):
                    for ii in combinations(range(n),k):
                        ref+=(-1 if k%2==0 else 1)*p[list(ii)].min(0).prod()
                assert abs(ref-hypervolume(p))<1e-12
    print('224 exact inclusion-exclusion cross-checks PASS')

if __name__=='__main__':selftest()
