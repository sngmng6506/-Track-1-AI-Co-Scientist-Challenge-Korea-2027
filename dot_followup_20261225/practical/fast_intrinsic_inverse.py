"""Continuous intrinsic-q inversion accelerator with strict kit closure check."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bounded'))
from smooth_leakage_circuit_model import ids,VDD
from mbcfet_kit.compact import PHIT
from smooth_interval import bounds
def intrinsic_inverse(cp,log_target):
    z=np.asarray(log_target,float)
    if not np.isfinite(z).all():raise ValueError('nonfinite desired log Ioff')
    L,H=bounds(cp,ids,VDD)
    if not np.all((L<z)&(z<H)):raise ValueError('strict log endpoint/bracket violation; no clipping')
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        I=np.power(10.,z);Rs=np.asarray(cp['Rs']);K=np.asarray(cp['K']);nphi=np.asarray(cp['n'])*PHIT;db=np.asarray(cp['dibl']);u=-I*Rs;w=VDD-2*I*Rs;q=I/K;den=w-.25*q;lo=.06*q/den;hi=(.06+w)*q/den
    good=np.isfinite(I)&(I>0)&np.isfinite(w)&(w>0)&np.isfinite(q)&(q>0)&np.isfinite(den)&(den>0)&np.isfinite(lo)&np.isfinite(hi)&(lo>0)&(hi>=lo)&np.isfinite(nphi)&(nphi>0)
    if not good.all():raise ValueError('intrinsic target outside monotone attainable interval')
    def value(T):
        a=.06+.25*T;b=w;mm=np.maximum(a,b);mn=np.minimum(a,b);den=mm*(1.+(mn/mm)**1.8)**(1./1.8);return (T/den)*w
    lo=np.nextafter(lo,0.);hi=np.nextafter(hi,np.inf)
    if not np.all((value(lo)<=q)&(q<=value(hi))):raise ValueError('analytical bracket not numerically enclosing root')
    for _ in range(48):
        mid=lo+(hi-lo)*.5;go=value(mid)<q;lo=np.where(go,mid,lo);hi=np.where(go,hi,mid)
    T=lo+(hi-lo)*.5;s=T/nphi
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        vt=u+db*w-nphi*(s+np.log(-np.expm1(-s)))
    if not (np.isfinite(vt).all() and np.all(vt>1e-9) and np.all(vt<2.)):raise ValueError('strict nominal Vt0 bracket violation')
    ih=ids({**cp,'Vt0':vt},0.,VDD);err=np.abs(np.log10(ih)-z)
    if not (np.isfinite(err).all() and np.all(err<1e-5)):raise ValueError('actual supplied kit ids closure failed')
    return vt,float(err.max())
