"""Generic Gaussian quadratic reduction and conditional residual bounds.
The reference is the FULL QUADRATIC, not any nonlinear/physical model.
No samples, circuit data, or MC.
"""
import math
import numpy as np
from scipy.stats import ncx2

def eigparts(a,H):
    a=np.asarray(a,float);H=np.asarray(H,float)
    if a.ndim!=1 or H.shape!=(a.size,a.size) or not np.allclose(H,H.T,rtol=1e-12,atol=1e-12):
        raise ValueError("finite symmetric H required")
    if not (np.isfinite(a).all() and np.isfinite(H).all()):
        raise ValueError("finite coefficients required")
    lam,U=np.linalg.eigh(H)
    return lam,U.T@a

def reduced(c,a,H,k,keep_all_linear=False,order="energy"):
    lam,b=eigparts(a,H)
    if not 0<=k<=len(lam):raise ValueError("invalid k")
    # For a fixed eigenbasis, energy is optimal for whole-coordinate dropping.
    # If all linear terms are kept, magnitude is optimal for Hessian truncation.
    w=lam**2/2 if order=="eigen" or keep_all_linear else b*b+lam**2/2
    order_idx=np.argsort(-w,kind="stable")
    keep=order_idx[:k];drop=order_idx[k:]
    a_new=b[keep];h_new=lam[keep];delta_b=b[drop]
    if keep_all_linear:
        # The retained marginal quadratic distribution includes one independent
        # aggregate Gaussian. The omitted quadratic is generally DEPENDENT on
        # that aggregate, so an independence-based convolution is not justified.
        a_new=np.r_[a_new,np.linalg.norm(delta_b)]
        h_new=np.r_[h_new,0.]
        delta_b=np.zeros_like(delta_b)
    return dict(c=float(c+.5*sum(lam[drop])),a=a_new,Hdiag=h_new,
                omitted_b=delta_b,omitted_lam=lam[drop],keep=keep,
                residual_variance=float(np.dot(delta_b,delta_b)+.5*np.dot(lam[drop],lam[drop])))

def moments(c,a,Hdiag):
    return float(c+.5*np.sum(Hdiag)),float(np.dot(a,a)+.5*np.dot(Hdiag,Hdiag))

def centered_residual_cgf(t,b,lam):
    b=np.asarray(b,float);lam=np.asarray(lam,float)
    x=t*lam
    if (x>=1).any():return math.inf
    return float(np.sum(-x/2-np.log1p(-x)/2+t*t*b*b/(2*(1-x))))

def radius(b,lam,p,upper=True):
    if not 0<p<1:raise ValueError("p must be in (0,1)")
    b=np.asarray(b,float);lam=np.asarray(lam,float)
    v=float(np.dot(b,b)+.5*np.dot(lam,lam))
    L=max(0.,float(np.max(lam if upper else -lam))) if len(lam) else 0.
    s=math.log(1/p)
    return math.sqrt(2*v*s)+L*s

def projected_error_variance(a,H,P):
    a=np.asarray(a);H=np.asarray(H);P=np.asarray(P)
    if not np.allclose(P.T,P) or not np.allclose(P@P,P):
        raise ValueError("orthogonal projector required")
    da=a-P@a;dH=H-P@H@P
    return float(da@da+.5*np.sum(dH*dH))

def test():
    a=np.array([0.,0.,5.]);H=np.diag([4.,2.,.1]);c=.7;mu,var=moments(c,a,np.diag(H))
    vals=[]
    for keep_linear,sel in ((False,"eigen"),(False,"energy"),(True,"eigen")):
        r=reduced(c,a,H,1,keep_linear,sel)
        m,v=moments(r["c"],r["a"],r["Hdiag"])
        np.testing.assert_allclose([m,v+r["residual_variance"]],[mu,var])
        vals.append(r["residual_variance"])
    np.testing.assert_allclose(vals,[27.005,10.,2.005])
    # Non-eigen rank1 can retain more joint linear/quadratic energy.
    H=np.diag([1.,0.]);a=np.array([1.,1.]);P=np.ones((2,2))/2
    assert projected_error_variance(a,H,P)<projected_error_variance(a,H,np.diag([1.,0.]))
    # Exact 1D centered lambda/2 chi-square tail (b=0)
    for sign in (1.,-1.):
        for p in (.1,.01,.001):
            lam=np.array([sign]);b=np.array([0.]);r=radius(b,lam,p,True)
            exact=ncx2.sf(2*r+1,1,0) if sign>0 else ncx2.cdf(max(0,1-2*r),1,0)
            assert exact<=p+1e-14
    # CGF derivative at 0 vanishes; second derivative gives exact residual variance.
    b=np.array([.2,1.]);lam=np.array([.4,-.1]);t=1e-4
    np.testing.assert_allclose((centered_residual_cgf(t,b,lam)+centered_residual_cgf(-t,b,lam))/t**2,np.dot(b,b)+.5*np.dot(lam,lam),rtol=1e-7)
    print("Exact variance, energy-versus-eigenvalue ranking, arbitrary projection, CGF and analytic tail checks PASS",vals)
if __name__=="__main__":test()
