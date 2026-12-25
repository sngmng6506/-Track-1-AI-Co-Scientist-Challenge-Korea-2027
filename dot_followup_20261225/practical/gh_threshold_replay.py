"""Frozen deterministic integration comparison: condition on p, quadrature n.
Fallback points are first two fixed process-legal shapes at .45/.50, no search.
"""
import time,json
import numpy as np
from scipy.special import ndtri,ndtr
from scipy.stats import qmc
from numpy.polynomial.hermite import hermgauss
from smooth_leakage_circuit_model import fit_model
from mbcfet_kit.compact import BOUNDS,DEV_KEYS,SPEC,VDD,ids,id_int,process_ok,CP_KEYS
start=time.time();M=fit_model('kit_area');print('fit',time.time()-start,flush=True)
keys=[k for k in DEV_KEYS if k!='Vth0']+['Wn','Wp'];bounds=np.array([BOUNDS[k if k not in ('Wn','Wp') else 'W'] for k in keys]);X=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);bd=dict(zip(keys,X.T));ix=np.flatnonzero(process_ok(bd))[:2];points=[(int(i),v) for i in ix for v in (.45,.50)];assert points==[(0,.45),(0,.50),(1,.45),(1,.50)]
G=SPEC['variation']['global_die_to_die_sigma'];sig=G['Vth_V'];T=3e-9/1.35;delta=.001090908
def Q(dim,m,seed):
 z=ndtri(qmc.Sobol(dim,scramble=True,seed=seed).random_base2(m));assert np.isfinite(z).all();return z
def cps(i,v,z):
 var={k:z[:,j]*G[tag] for j,(k,tag) in enumerate([('dLg','Lg_nm'),('dTsh','Tsh_nm'),('dW','W_nm'),('dTis','Tis_nm')])}
 d={k:bd[k][i] for k in keys if k not in ('Wn','Wp')};d['Vth0']=v;out=M(dict(d,W=bd['Wn'][i]),'n',var),M(dict(d,W=bd['Wp'][i]),'p',var)
 for c in out:assert all(np.isfinite(c[k]).all() and (c[k]>0).all() for k in CP_KEYS) and np.all(c['n']>=1)
 return out
def cond(cn,cp,zn):
 cn=dict(cn);cn['Vt0']=cn['Vt0']+sig*zn;assert np.isfinite(cn['Vt0']).all() and (cn['Vt0']>0).all();I=ids(cn,0.,VDD);assert np.isfinite(I).all() and (I>0).all();y=2*T-I;u=-y*cp['Rs'];w=VDD-2*y*cp['Rs'];active=(y>0)&(w>0);uu=np.where(active,u,0.);ww=np.where(active,w,0.)
 lo=np.full(y.shape,-.2);hi=np.full(y.shape,.2)
 def f(v):return id_int(dict(cp,Vt0=cp['Vt0']+v),uu,ww)-y
 below=active&(f(lo)<=0);above=active&(f(hi)>0);inside=active&~below&~above
 for _ in range(24):
  mid=(lo+hi)/2;gt=f(mid)>0;lo=np.where(gt,mid,lo);hi=np.where(gt,hi,mid)
 U=np.where(y<=0,1.,0.);L=U.copy();U=np.where(below,ndtr(-.2/sig),U);U=np.where(above,1.,U);L=np.where(above,ndtr(.2/sig),L);U=np.where(inside,ndtr(hi/sig),U);L=np.where(inside,ndtr(lo/sig),L)
 assert not (inside&((f(lo)<=0)|(f(hi)>0))).any();assert np.isfinite(U).all() and (U>=L).all() and (U<=1).all();return U,L
R={}
for a,(i,v) in enumerate(points):
 for m,seed in [(8,271210),(10,271211)]:
  ts=time.time();Z=Q(4,m,seed);cn,cp=cps(i,v,Z);print('GH_CP',a,len(Z),time.time()-ts,flush=True);cn={k:np.asarray(u)[:,None] for k,u in cn.items()};cp={k:np.asarray(u)[:,None] for k,u in cp.items()}
  for h in (16,32):
   ts=time.time();x,w=hermgauss(h);w=w/np.sqrt(np.pi);U,L=cond(cn,cp,np.sqrt(2)*x[None,:]);p=float(np.mean(U@w));gap=float(np.mean((U-L)@w));R['GH',a,m,h]=p;print('GH',a,2**m,h,p,gap,'cp_rows',2*len(Z),'cond_rows',len(Z)*h,'seconds_after_cp',time.time()-ts,flush=True)
for a,(i,v) in enumerate(points):
 for m,seed in [(8,271206),(10,271207),(13,271206),(15,271207)]:
  ts=time.time();Z=Q(5,m,seed);uu=[];gg=[]
  for chunk in np.array_split(Z,max(1,int(np.ceil(len(Z)/4096)))):
   cn,cp=cps(i,v,chunk[:,:4]);U,L=cond(cn,cp,chunk[:,4]);uu.append(U);gg.append(U-L)
  p=float(np.concatenate(uu).mean());gap=float(np.concatenate(gg).mean());R['QMC',a,m,0]=p;print('QMC',a,2**m,p,gap,'cp_rows',2*len(Z),'cond_rows',len(Z),'seconds',time.time()-ts,flush=True)
gh=max(abs(R['GH',a,8,32]-R['GH',a,10,32]) for a in range(4));same=max(abs(R['QMC',a,8,0]-R['QMC',a,10,0]) for a in range(4));equal=max(abs(R['QMC',a,13,0]-R['QMC',a,15,0]) for a in range(4));order=max(abs(R['GH',a,10,16]-R['GH',a,10,32]) for a in range(4));finegap=max(abs(R['GH',a,10,32]-R['QMC',a,15,0]) for a in range(4));print('SUMMARY',gh,same,equal,order,finegap,'pass',gh<=.5*same and order<=.1*delta,'elapsed',time.time()-start,flush=True)
