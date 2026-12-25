"""Locked deterministic one-model conditional tail integration; no MC."""
import os,sys,json,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc,norm
from scipy.special import ndtr
from circuit_model import fit_model
from mbcfet_kit import compact as c
from mbcfet_kit.variation import G
HERE=Path(__file__).resolve().parent
delta=.001090908;leakcap=3e-9/1.35;z99=norm.ppf(.99)
keys=[k for k in c.DEV_KEYS if k!='Vth0']+['Wn','Wp']
bounds=np.array([c.BOUNDS[k if k not in ('Wn','Wp') else 'W'] for k in keys])
sig=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
def norm_sob(m,seed):
    q=qmc.Sobol(5,scramble=True,seed=seed).random_base2(m)
    assert np.all((q>0)&(q<1))
    return norm.ppf(q)*sig[None,:]
q256=norm_sob(8,271206);q1024=norm_sob(10,271207)
model=fit_model('kit_area')
def shape_dict(x,V,w,expand=True):
    d={k:x[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')};d['Vth0']=np.asarray(V);d['W']=x[:,keys.index(w)]
    return {k:v[:,None] for k,v in d.items()} if expand else d
def cond_batch(x,V,Z):
    z={k:Z[:,j][None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis'])}
    n=model(shape_dict(x,V,'Wn'),'n',{**z,'dVt':Z[:,4][None,:]})
    p=model(shape_dict(x,V,'Wp'),'p',z)
    ni=c.ids(n,0,c.VDD)
    y=2*leakcap-ni;w=c.VDD-2*y*p['Rs'];u=-y*p['Rs']
    result=np.zeros_like(y);result[y<=0]=1
    active=(y>0)&(w>0)
    if active.any():
        zz=y[active]; uu=u[active];ww=w[active]
        base={k:p[k][active] for k in ['Vt0','dibl','n','K']}
        def fn(shift):
            b={**base,'Vt0':base['Vt0']+shift}
            return c.id_int(b,uu,ww)-zz
        lo=np.full(len(zz),-.2);hi=np.full(len(zz),.2);flo=fn(lo);fhi=fn(hi)
        upper=np.ones(len(zz))
        low=(flo<=0);upper[low]=ndtr(-.2/G['Vth_V'])
        both=(flo>0)&(fhi<=0)
        for _ in range(24):
            mid=(lo+hi)/2;positive=fn(mid)>0
            lo=np.where(both&positive,mid,lo);hi=np.where(both&~positive,mid,hi)
        upper[both]=ndtr(hi[both]/G['Vth_V'])
        result[active]=upper
    assert np.all(np.isfinite(result)) and np.all((result>=0)&(result<=1))
    return result.mean(1)
def risk(x,V,Z):
    return np.concatenate([cond_batch(x[i:i+24],V[i:i+24],Z) for i in range(0,len(x),24)])
def delay(x,V):
    a=np.zeros((13,6));a[1::2]=.1*np.eye(6);a[2::2]=-.1*np.eye(6)
    z={k:(a[:,j]*sig[j])[None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis'])}
    n=model(shape_dict(x,V,'Wn'),'n',{**z,'dVt':a[:,4][None,:]*sig[4]})
    p=model(shape_dict(x,V,'Wp'),'p',{**z,'dVt':a[:,5][None,:]*sig[4]})
    m=c.logic_metrics(n,p); t=m['tpd'];assert np.all(t>0) and np.all(np.isfinite(t))
    L=np.log(t);sd=np.linalg.norm((L[:,1::2]-L[:,2::2])/.2,axis=1)
    return np.exp(L[:,0]+z99*sd)*1e12
def support(x):
    p=np.ones(len(x))
    for k,s in [('Lg',sig[0]),('Tsh',sig[1]),('Tis',sig[3])]:
        lo,hi=c.BOUNDS[k];v=x[:,keys.index(k)]
        p*=ndtr((hi-v)/s)-ndtr((lo-v)/s)
    lo,hi=c.BOUNDS['W'];u=x[:,keys.index('Wn')];v=x[:,keys.index('Wp')];s=sig[2]
    p*=ndtr((hi-np.maximum(u,v))/s)-ndtr((lo-np.minimum(u,v))/s)
    return 1-p
def monotonic(a,decrease=True):
    d=np.diff(a,axis=1); tol=1e-6*np.maximum(np.abs(a[:,1:]),np.abs(a[:,:-1]))
    return (d<=tol).all(1) if decrease else (d>=-tol).all(1)
def main():
    ts=time.monotonic()
    x=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1])
    x=x[c.process_ok({k:x[:,keys.index(k)] for k in keys if k not in ('Wn','Wp')})]
    grid=np.linspace(.25,.5,17);nn=len(x)
    risks=[];ds=[]
    for v in grid:
        r=risk(x,np.full(nn,v),q256);d=delay(x,np.full(nn,v));risks.append(r);ds.append(d)
    R=np.array(risks).T;D=np.array(ds).T
    good=monotonic(R)&monotonic(D,False)&(R<=delta).any(1)
    ii=np.flatnonzero(good);first=np.argmax(R[ii]<=delta,axis=1);sel=x[ii]
    hi=grid[first].copy();lo=grid[np.maximum(first-1,0)].copy();active=first>0
    for _ in range(10):
        mid=(hi+lo)/2;r=risk(sel,mid,q256);safe=r<=delta
        hi=np.where(active&safe,mid,hi);lo=np.where(active&~safe,mid,lo)
    a=risk(sel,hi,q256);b=risk(sel,hi,q1024);d=delay(sel,hi);sup=support(sel);stable=(a<=delta)&(b<=delta);grid_d=D[ii,first]
    out=dict(legal=nn,risk_monotone=int(monotonic(R).sum()),delay_monotone=int(monotonic(D,False).sum()),bracketed=len(ii),lower_endpoint=int((first==0).sum()),root_256_pass=int((a<=delta).sum()),independent_1024_pass=int(stable.sum()),max_256_1024_abs=float(np.max(np.abs(a-b))) if len(a) else None,seconds=time.monotonic()-ts,classes={})
    for name,slim,dlim in [('A',.75,6.60),('B',.35,6.85)]:
        m=stable&(sup<=slim);g=m&(d<=dlim)
        out['classes'][name]=dict(stable_support_count=int(m.sum()),speed_pass=int(g.sum()),best_delay_ps=float(d[m].min()) if m.any() else None,best_grid_delay_ps=float(grid_d[m].min()) if m.any() else None,max_same_shape_gain_ps=float((grid_d-d)[m].max()) if m.any() else None)
    print(json.dumps(out,indent=2));(HERE/'conditional_logic_aggregate.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
