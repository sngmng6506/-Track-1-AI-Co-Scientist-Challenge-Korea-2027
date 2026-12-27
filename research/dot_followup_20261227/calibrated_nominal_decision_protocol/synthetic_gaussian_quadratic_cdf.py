"""Synthetic-only deterministic Gaussian-quadratic CDF reference.

The characteristic-function tail bound is analytic for a quadratic surrogate.
Adaptive integration error estimates are numerical, not an interval certificate.
No physical circuit risk or design data is modeled here.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm, ncx2

class QuadraticCDF:
    def __init__(self,f0,a,H):
        a=np.asarray(a,float); H=np.asarray(H,float)
        if a.ndim!=1 or H.shape!=(len(a),len(a)) or not np.allclose(H,H.T,atol=1e-13,rtol=1e-13):
            raise ValueError("symmetric Hessian required")
        self.mean=float(f0+.5*np.trace(H))
        self.sd=float(np.sqrt(a@a+.5*np.sum(H*H)))
        if not self.sd>0: raise ValueError("degenerate quadratic")
        l,U=np.linalg.eigh(H)
        self.l=l/self.sd; self.b=(U.T@a)/self.sd; self.c=(f0-self.mean)/self.sd
    def _tail_bound(self,T):
        l,b=self.l,self.b
        # monotone exponential factor; individual denominators can be bounded
        # by t*abs(l), yielding a power-law integrable bound for chosen axes.
        expo=-.5*np.sum((T*b)**2/(1+(T*l)**2))
        x=np.sort(np.abs(l[l!=0]))[::-1]
        if len(x)==0: return 0.
        logs=expo+np.log(2/np.arange(1,len(x)+1))-.5*np.arange(1,len(x)+1)*np.log(T)-.5*np.cumsum(np.log(x))-math.log(math.pi)
        return float(np.exp(np.min(logs)))
    def cdf(self,value,tol=1e-8,max_T=4096):
        x=(value-self.mean)/self.sd
        l,b=self.l,self.b
        if np.all(l==0): return float(norm.cdf(x)),0.
        T=1.
        while self._tail_bound(T)>tol/4 and T<max_T:T*=2.
        tail=self._tail_bound(T)
        if tail>tol/4: raise ArithmeticError("CF tail not resolved within cap")
        def integrand(t):
            if t==0:return -x
            w=1-1j*t*l
            logphi=1j*t*(self.c-x)-.5*np.log(w).sum()-.5*t*t*np.sum(b*b/w)
            return float(np.exp(logphi).imag/t)
        v,e=quad(integrand,0,T,epsabs=math.pi*tol/4,epsrel=0,limit=3000)
        val=.5-v/math.pi; err=e/math.pi+tail
        if not np.isfinite(val) or err>tol or val < -err or val > 1+err:
            raise ArithmeticError("CDF integration quality HOLD")
        return float(np.clip(val,0,1)),float(err)
    def quantile(self,p,tol=1e-8):
        if not 0<p<1:raise ValueError("positive interior probability")
        f=lambda z:self.cdf(z,tol=tol)[0]-p
        lo=self.mean-10*self.sd; hi=self.mean+10*self.sd
        while f(lo)>0:lo=self.mean+2*(lo-self.mean)
        while f(hi)<0:hi=self.mean+2*(hi-self.mean)
        q=brentq(f,lo,hi,xtol=max(1e-12,self.sd*1e-8),rtol=1e-12)
        if abs(f(q))>3*tol:raise ArithmeticError("quantile CDF check")
        return q

def test():
    q=QuadraticCDF(2.,[3.,-4.],np.zeros((2,2))).quantile(.99)
    np.testing.assert_allclose(q,2+5*norm.ppf(.99),rtol=1e-8)
    # Rank six isotropic quadratic with noncentral linear term.
    dim=6; a=np.full(dim,.4); h=.8
    q=QuadraticCDF(1.,a,h*np.eye(dim)).quantile(.99,tol=1e-6)
    true=1+h/2*(ncx2.ppf(.99,dim,np.sum((a/h)**2))-np.sum((a/h)**2))
    np.testing.assert_allclose(q,true,rtol=1e-5)
    # Symmetric indefinite distribution; CDF at its center exactly .5.
    B=np.diag([.7,.5,.3,-.7,-.5,-.3])
    d=QuadraticCDF(0.,np.ones(6)*.5,B)
    np.testing.assert_allclose(d.cdf(0.,tol=1e-6)[0],.5,atol=1e-6)
    print("Gaussian, noncentral chi-square and symmetric indefinite CDF tests PASS")

if __name__=='__main__':
    test()
