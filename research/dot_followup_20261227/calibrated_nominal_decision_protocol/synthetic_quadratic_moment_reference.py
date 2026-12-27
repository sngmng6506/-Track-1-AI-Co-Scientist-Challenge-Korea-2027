"""Synthetic arithmetic only for whitened normal perturbations."""
import numpy as np

def quadratic_moments(f0, a, H):
    """Exact mean/variance for the quadratic surrogate, not the nonlinear device."""
    a=np.asarray(a,dtype=float); H=np.asarray(H,dtype=float)
    if a.ndim!=1 or H.shape!=(a.size,a.size) or not np.allclose(H,H.T):
        raise ValueError("symmetric Hessian in whitened coordinates required")
    return float(f0+.5*np.trace(H)),float(a@a+.5*np.sum(H*H))

def independent_difference(mu_a,var_a,mu_b,var_b):
    return mu_a-mu_b,var_a+var_b

def test():
    # E[Z^2]=1, Var(Z^2)=2; E[Z^3]=0 for Z~N(0,1).
    m,v=quadratic_moments(2.,np.array([3.]),np.array([[4.]]))
    assert (m,v)==(4.,17.)
    ma,va=quadratic_moments(1.,np.array([1.,2.]),np.array([[3.,.4],[.4,2.]]))
    mb,vb=quadratic_moments(.4,np.array([.5]),np.array([[.3]]))
    H=np.array([[3.,.4,0.],[.4,2.,0.],[0.,0.,-.3]])
    d=quadratic_moments(.6,np.array([1.,2.,-.5]),H)
    np.testing.assert_allclose(d,independent_difference(ma,va,mb,vb))
    print("Gaussian quadratic surrogate moments and independent difference PASS")

if __name__=="__main__":
    test()
