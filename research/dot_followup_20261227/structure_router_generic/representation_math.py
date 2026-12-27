"""Generic structure-aware representation checks: no circuit/data/MC."""
import math
import numpy as np

def expjet(c):
    """Formal ordinary-power-series exp(c(t)-c(0)) through available degree."""
    c=np.asarray(c,float); b=np.zeros_like(c);b[0]=1.
    for k in range(1,len(b)):
        b[k]=sum(j*c[j]*b[k-j] for j in range(1,k+1))/k
    return b

def pade(c,m,n):
    """Educational rational matching, pole protection on real [0,1] for degree <=2."""
    c=np.asarray(c,float)
    assert c.shape==(m+n+1,) and 1<=n<=2
    A=np.array([[c[k-j] if k>=j else 0. for j in range(1,n+1)] for k in range(m+1,m+n+1)])
    if np.linalg.cond(A)>1e12:return None
    q=np.r_[1.,np.linalg.solve(A,-c[m+1:])]
    p=np.convolve(c,q)[:m+1]
    vals=[np.sum(q),1.]
    if n==2 and q[2]>0:
        t=-q[1]/(2*q[2])
        if 0<t<1:vals.append(np.polynomial.polynomial.polyval(t,q))
    if min(vals)<=1e-6*np.sum(abs(q)):return None
    return float(np.sum(p)/np.sum(q))
def test():
    # Smooth exactly multiplicative positive response: log-linear exact.
    logjet=np.array([0.,1.7,0.,0.,0.]);r=expjet(logjet);truth=np.exp(1.7)
    assert abs(np.exp(sum(logjet))-truth)<1e-12
    assert abs(sum(r)-truth)>1e-2
    # Exactly rational function on the finite segment: equal low-order jet
    # reconstructs P[1/1]; truncated polynomial has nonzero error.
    z=.6;c=np.array([z**i for i in range(5)])
    assert abs(pade(c[:3],1,1)-1/(1-z))<1e-12
    # Finite-jet counterexample: rational and its fourth-order truncation share
    # all the available coefficients. At t=1 their values disagree.
    x0=sum(c);x1=1/(1-z)
    assert abs(x1-x0)>0
    print("Log-affine, rational recurrence and identical finite-jet counterexample checks passed.")
    print("Equal fourth-jet target gap:",float(x1-x0))
if __name__=='__main__':test()
