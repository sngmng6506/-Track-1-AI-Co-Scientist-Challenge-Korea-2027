"""Model-only cached risk, preserving legacy finite bisection decisions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/p) for p in ('practical','task1_vt_offset')]
import offset_circuit_model
from mbcfet_kit import compact as c
from mbcfet_kit.variation import G
KEYS=[k for k in c.DEV_KEYS if k!='Vth0']+['Wn','Wp']
SIG_V=G['Vth_V']
NSTEP=24
EDGE=.2

def geometry(x,V,width):
    d={k:x[:,i,None] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}
    d['Vth0']=np.asarray(V)[:,None]
    d['W']=x[:,KEYS.index(width),None]
    return d

def cache(model,x,V,Z):
    """A chunk of shapes at fixed Vth, all nodes. No fit or MC."""
    x=np.asarray(x);V=np.asarray(V);Z=np.asarray(Z)
    if x.shape!=(len(V),len(KEYS)) or Z.ndim!=2 or Z.shape[1]!=5:
        raise ValueError('shape contract')
    var={k:Z[:,j][None,:] for j,k in enumerate(('dLg','dTsh','dW','dTis'))}
    n=model(geometry(x,V,'Wn'),'n',{**var,'dVt':Z[:,4][None,:]})
    p=model(geometry(x,V,'Wp'),'p',var)
    ni=c.ids(n,0,c.VDD)
    pd={k:p[k] for k in ('Vt0','dibl','n','K','Rs')}
    if ni.shape!=(len(V),len(Z)) or not np.isfinite(ni).all() or (ni<0).any():
        raise ValueError('invalid sampled current')
    if any(y.shape!=ni.shape or not np.isfinite(y).all() or (y<=0).any()for y in pd.values()):
        raise ValueError('invalid cached integrated CP')
    return ni,pd

def _bisect(fn,m):
    lo=np.full(m,-EDGE);hi=np.full(m,EDGE)
    for _ in range(NSTEP):
        mid=(lo+hi)/2
        positive=fn(mid)>0
        lo=np.where(positive,mid,lo)
        hi=np.where(positive,hi,mid)
    return hi

def _conditional(cap,ni,p,fast=True,diagnostics=None):
    if not np.isfinite(cap) or cap<=0:
        raise ValueError('invalid cap')
    y=2*cap-ni;w=c.VDD-2*y*p['Rs'];u=-y*p['Rs']
    result=np.zeros_like(y);result[y<=0]=1.
    active=(y>0)&(w>0)
    if not active.any():
        return result.mean(1)
    yy=y[active];ww=w[active];uu=u[active]
    cp={k:p[k][active] for k in ('Vt0','dibl','n','K')}
    def f(cp,uu,ww,yy,shift):
        return c.id_int({**cp,'Vt0':cp['Vt0']+shift},uu,ww)-yy
    flo=f(cp,uu,ww,yy,-EDGE);fhi=f(cp,uu,ww,yy,EDGE)
    low=(flo<=0);both=(flo>0)&(fhi<=0)
    upper=np.ones(len(yy));upper[low]=ndtr(-EDGE/SIG_V)
    if both.any():
        C={k:v[both] for k,v in cp.items()};U=uu[both];W=ww[both];Y=yy[both];m=len(Y)
        if fast:
            # Internal target: K*t*W/((.06+.25t)^1.8+W^1.8)^(1/1.8)
            # = Y. F(t) is a contraction with slope <= .25*rho (<1).
            # L=F(0) <= t*, H=L/(1-.25*rho) >= t* by norm Lipschitz.
            shift=np.full(m,np.nan);eligible=(Y<4*C['K']*W)
            ii=np.flatnonzero(eligible)
            if len(ii):
                R=Y[ii]/(C['K'][ii]*W[ii]);Wi=W[ii]
                def F(t):return R*((.06+.25*t)**1.8+Wi**1.8)**(1/1.8)
                L=F(0.);H=L/(1-.25*R)
                for _ in range(5):
                    L=F(L);H=F(H)
                T=(L+H)/2
                a=T/(C['n'][ii]*c.PHIT)
                with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
                    shift[ii]=U[ii]+C['dibl'][ii]*Wi-C['Vt0'][ii]-C['n'][ii]*c.PHIT*(a+np.log(-np.expm1(-a)))
            # Restore precisely the original finite-grid upper bound, NOT an
            # inferred unconservative point. Verify original signs at both ends.
            step=2*EDGE/(2**NSTEP)
            finite=np.isfinite(shift)&(shift>=-EDGE)&(shift<=EDGE)
            grid=np.zeros(m);grid[finite]=np.ceil((shift[finite]+EDGE)/step)
            grid=np.clip(grid,1,2**NSTEP)
            hi=-EDGE+step*grid;lo=-EDGE+step*(grid-1)
            fL=f(C,U,W,Y,lo);fH=f(C,U,W,Y,hi)
            ok=finite & (fL>0)&(fH<=0)
            bad=~ok
            if bad.any():
                CB={k:v[bad] for k,v in C.items()}
                hi[bad]=_bisect(lambda s:f(CB,U[bad],W[bad],Y[bad],s),int(bad.sum()))
            if diagnostics is not None:
                diagnostics['both_nodes']=diagnostics.get('both_nodes',0)+m
                diagnostics['fallback_nodes']=diagnostics.get('fallback_nodes',0)+int(bad.sum())
            upper[both]=ndtr(hi/SIG_V)
        else:
            hi=_bisect(lambda s:f(C,U,W,Y,s),m)
            upper[both]=ndtr(hi/SIG_V)
    result[active]=upper
    if not np.isfinite(result).all() or (result<0).any() or (result>1).any():
        raise ValueError('invalid probability')
    return result.mean(1)

def risks_cached(cached,cap,fast=True,diagnostics=None):
    return _conditional(cap,*cached,fast=fast,diagnostics=diagnostics)

def risk(model,x,V,Z,cap,chunk=24,fast=True,diagnostics=None):
    """Drop-in per-cap risk; same offset model and original guard. 1D result."""
    x=np.asarray(x);V=np.asarray(V)
    if not len(x):
        return np.empty(0)
    return np.concatenate([risks_cached(cache(model,x[i:i+chunk],V[i:i+chunk],Z),cap,fast=fast,diagnostics=diagnostics) for i in range(0,len(x),chunk)])

def risks_multi(model,x,V,Z,caps,chunk=24,fast=True,diagnostics=None):
    """Evaluate fixed caps per shape, keeping CP cache per chunk only."""
    x=np.asarray(x);V=np.asarray(V)
    parts=[]
    for i in range(0,len(x),chunk):
        z=cache(model,x[i:i+chunk],V[i:i+chunk],Z)
        parts.append(np.stack([risks_cached(z,C,fast,diagnostics) for C in caps]))
    return np.concatenate(parts,axis=1) if parts else np.empty((len(caps),0))
