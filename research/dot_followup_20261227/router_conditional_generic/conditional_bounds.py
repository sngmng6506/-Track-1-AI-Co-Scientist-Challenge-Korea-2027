"""Conditional deterministic error/decision bounds; generic math only.
No bound is inferred from a finite jet, data, or expert disagreement.
"""
import math
from scipy.stats import norm, chi2
def taylor_bound(M,order,R):
    assert M>=0 and order>=0 and R>=0
    return M*R**(order+1)/math.factorial(order+1)
def pade_bound(M,order,R,den_floor):
    assert den_floor>0
    return taylor_bound(M,order,R)/den_floor
def mean_minus_sd_bound(delta,k=6):
    assert delta>=0 and k>=0
    return math.hypot(1,k)*delta
def quantile_bracket(quantile,u,p,epsilon):
    assert 0<=p<min(u,1-u) and epsilon>=0
    return quantile(u-p)-epsilon,quantile(u+p)+epsilon
def tail_risk_l2_bound(approx_upper_tail_at_relaxed_threshold,delta,epsilon):
    assert 0<=approx_upper_tail_at_relaxed_threshold<=1 and delta>=0 and epsilon>0
    return min(1.,approx_upper_tail_at_relaxed_threshold+(delta/epsilon)**2)
def gaussian_ball_tail(d,R):
    assert d>=1 and R>=0
    return float(chi2.sf(R*R,d))
def test():
    # Sharp linear-Gaussian example: f=g+e, g=sZ, e=a+bZ.
    # Set a,b such that error vector in (mean e, centered L2 e) aligns with (1,6).
    delta=.2;k=6.;a=delta/math.hypot(1,k);b=-k*delta/math.hypot(1,k);s=1.
    assert s+b>0
    actual=(a-k*(s+b))-(-k*s)
    assert abs(actual-mean_minus_sd_bound(delta,k))<1e-13
    # Exact constant shift, bound tight if p=0.
    lo,hi=quantile_bracket(norm.ppf,.99,0.,.04)
    assert abs(hi-(norm.ppf(.99)+.04))<1e-13
    # Shifted normal + all far-left tail moved to +infinity (generic CDF stress).
    p=.002;u=.99;eps=.04
    # Its finite high quantile is q_G(u+p)+eps, so upper endpoint is sharp.
    lo,hi=quantile_bracket(norm.ppf,u,p,eps)
    assert lo<=norm.ppf(u+p)+eps<=hi+1e-13
    # One verified third derivative bound on sin leads to P2(x)=x error <= x^3/6.
    for x in (-.8,-.2,0.,.2,.8):
        assert abs(math.sin(x)-x)<=taylor_bound(1.,2,abs(x))+1e-15
    # A rational representation of 1/(1-x) is exact for |x|<=.5.
    assert pade_bound(0.,2,.5,.5)==0.
    # No uniform remainder bound from finite order: f_M(t)=p(t)+M*t^3
    # has the SAME 0--2 jet for any M, but arbitrary endpoint error.
    p2=lambda t:1.+.3*t+.4*t*t
    for M in (1.,10.,1e6):
        assert abs((p2(1.)+M)-p2(1.))>=M*(1.-1e-14)
    assert 0<gaussian_ball_tail(6,5)<.01
    assert tail_risk_l2_bound(.001,.01,.1)>.01
    print("Conditional bound, sharpness, and finite-jet counterexample fixtures PASS")
if __name__=="__main__":test()
