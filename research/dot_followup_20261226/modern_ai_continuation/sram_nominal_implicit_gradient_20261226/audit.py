import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,numpy as np
from pathlib import Path
from scipy.special import expit
P=Path('track1_private');sys.path.insert(0,str(P/'task1_vt_offset'));import offset_checkpoint_export as oe
from mbcfet_kit.compact import *
m,_,_=oe.load(P/'task1_vt_offset/checkpoint_private')
GEO=DEV_KEYS+['W']; keys=['Vt0','dibl','n','K','Rs','Cint','Cside']
rows=json.loads((P/'sram_trust_pareto_20261226/PRIVATE_DISCOVERY.json').read_text())['rows']['anchors']
assert len(rows)==5
X=np.array([r['x'] for r in rows]); assert X.shape==(5,10) and len(set(map(tuple,X)))==5
B=np.array([BOUNDS[k] for k in DEV_KEYS+['W']*3]); span=B[:,1]-B[:,0]; E=np.diag(span)
roles=[('n',9),('n',8),('p',7),('n',8),('p',7)]
def legal(x):return bool(np.all((x>=B[:,0])&(x<=B[:,1])) and process_ok(dict(zip(DEV_KEYS,x[:7]))))
assert all(legal(x) for x in X)
def inputs(x,p,k):return dict(zip(GEO,np.r_[x[:7],x[k]]))
def value(x):
 cp=[m(inputs(x,p,k),p) for p,k in roles];a=sram_metrics(*cp)
 return np.array([float(a[k]) for k in ('rm','wm','iread')])*[1e3,1e3,1e6],a,cp
def carrier(x,p,k,cp):
 v=np.r_[x[:7],x[k]]; D=E[np.r_[np.arange(7),k],:]; f=v.copy();li=[0,1,2,3,4,7]
 f[li]=np.log(f[li]);D[li]/=v[li,None]
 sx,poly,sp,sy,mdl,sh=m.m[p];z=(f-sx.mean_)/sx.scale_; dz=D/sx.scale_[:,None]
 powers=poly.powers_;pp=np.prod(z[None,:]**powers,axis=1);dp=np.zeros((len(pp),8))
 for j in range(8):
  ix=powers[:,j]>0;pw=powers[ix].copy();pw[:,j]-=1;dp[ix,j]=powers[ix,j]*np.prod(z[None,:]**pw,axis=1)
 u=(pp-sp.mean_)/sp.scale_;du=(dp@dz)/sp.scale_[:,None]
 a=(mdl.coef_@u+mdl.intercept_)*sy.scale_+sy.mean_; da=(mdl.coef_@du)*sy.scale_[:,None]
 per=2*NSH*(v[7]+v[1]);dper=2*NSH*(E[k]+E[1]);a[3]+=np.log(per);da[3]+=dper/per;a[5]+=np.log(per*v[0]);da[5]+=dper/per+E[0]/v[0]
 sc,rd,sxtrain,ell,sol=m.offset_m[p]; diff=z-sxtrain;ker=np.exp(-np.sum(diff*diff,axis=1)/(2*ell*ell));kgrad=(-ker[:,None]*diff/ell**2).T@sol[:,0]
 vt=v[6]+float((rd.coef_@u+rd.intercept_+ker@sol)*sc.scale_+sc.mean_);dvt=E[6]+sc.scale_[0]*(rd.coef_.reshape(-1)@du+kgrad@dz)
 val=np.exp(a);grad=val[:,None]*da;val[2]+=1;val[0]=vt;grad[0]=dvt
 val[4]*=sum(sh[0]);grad[4]*=sum(sh[0]);val[6]*=sum(sh[1]);grad[6]*=sum(sh[1])
 actual=np.array([float(cp[k]) for k in keys]);parity=np.max(np.abs(val-actual)/np.maximum(np.abs(actual),1e-30));assert parity<1e-10
 return {k:np.r_[grad[i],0.] for i,k in enumerate(keys)},float(parity)
def inner(cp,d,vg,vd,dvg,dvd):
 assert vd>0
 nphi=float(cp['n'])*PHIT;dn=d['n']*PHIT;t=vg-float(cp['Vt0'])+float(cp['dibl'])*vd;dt=dvg-d['Vt0']+vd*d['dibl']+float(cp['dibl'])*dvd
 u=t/nphi;soft=np.logaddexp(0,u);sig=expit(u);q=nphi*soft;dq=(soft-sig*u)*dn+sig*dt
 sat=.06+.25*q;rr=vd/sat;dr=dvd/sat-.25*vd/sat**2*dq;A=1+rr**1.8;ff=rr*A**(-1/1.8);df=A**(-1/1.8-1)*dr
 return float(cp['K'])*(dq*ff+q*df)+d['K']*q*ff
def current(cp,d,vg,vd,dvg,dvd):
 I=float(ids(cp,vg,vd));rs=float(cp['Rs']);gg=vg-I*rs;dd=vd-2*I*rs;z=np.zeros(len(dvg));basis=z.copy();basis[-1]=1;zero={k:z for k in d}
 ig=inner(cp,zero,gg,dd,basis,z)[-1];idv=inner(cp,zero,gg,dd,z,basis)[-1];denom=1+rs*(ig+2*idv);assert np.isfinite(denom) and denom>0
 return inner(cp,d,gg,dd,dvg-I*d['Rs'],dvd-2*I*d['Rs'])/denom,denom
def jac(x,a,cp):
 gd=[];par=[]
 for j,(p,k) in enumerate(roles):
  g,err=carrier(x,p,k,cp[j]);gd.append(g);par.append(err)
 z=np.zeros(11);e=z.copy();e[-1]=1;den=[];rootd=[]
 def i(j,vgs,vds,dg,dd):
  a,nn=current(cp[j],gd[j],vgs,vds,dg,dd);den.append(nn);return a
 vm,v0,vw=[float(a[k]) for k in ('vm','v0','vw')]
 def implicit(a):
  t=a[-1];assert np.isfinite(t) and abs(t)>1e-12;rootd.append(abs(t)*1e6);return np.r_[-a[:-1]/t,0.]
 dv=implicit(i(3,vm,vm,e,e)-i(4,VDD-vm,VDD-vm,-e,-e));d0=implicit(i(1,VDD,v0,z,e)-i(0,VDD-v0,VDD-v0,-e,-e));dw=implicit(i(0,VDD,vw,z,e)-i(2,VDD,VDD-vw,z,-e));di=i(1,VDD,v0,z,d0)
 return np.stack([(dv-d0)[:-1]*1e3,(dv-dw)[:-1]*1e3,di[:-1]*1e6]),max(par),min(den),min(rootd)
reports=[];J=[];P=[];den=[];root=[]
for x in X:
 val,a,cp=value(x);j,p,d,r=jac(x,a,cp);J.append(j);P.append(p);den.append(d);root.append(r)
for h in [.0016,.0008]:
 fd=[];kinds={'central':0,'one_sided':0,'unavailable':0}
 for x in X:
  y=value(x)[0];o=np.empty((3,10))
  for k in range(10):
   d=h*E[k];p=legal(x+d);n=legal(x-d)
   if p and n:o[:,k]=(value(x+d)[0]-value(x-d)[0])/(2*h);kinds['central']+=1
   elif p and legal(x+2*d):o[:,k]=(-3*y+4*value(x+d)[0]-value(x+2*d)[0])/(2*h);kinds['one_sided']+=1
   elif n and legal(x-2*d):o[:,k]=(3*y-4*value(x-d)[0]+value(x-2*d)[0])/(2*h);kinds['one_sided']+=1
   else:o[:,k]=np.nan;kinds['unavailable']+=1
  fd.append(o)
 fd=np.array(fd);j=np.array(J);err=np.abs(j-fd);tol=np.maximum(1.,.02*np.abs(fd));good=err<=tol
 reports.append(dict(h=h,probe_kinds=kinds,valid=int(np.isfinite(fd).sum()),within_absolute_or_2percent=int(good.sum()),components_each=good.sum(axis=(0,2)).tolist(),max_error_per_output=np.nanmax(err,axis=(0,2)).tolist(),mae_each=np.nanmean(err,axis=(0,2)).tolist(),norm_relative_each=(np.linalg.norm(err,axis=(0,2))/np.linalg.norm(fd,axis=(0,2))).tolist()))
summary=dict(scope='nominal continuous implicit derivative at unchanged discrete helper roots; NOT AD through bisection or MC gradient; frozen five SRAM anchors; per full legal normalized input derivative mV or microA',anchors=5,carrier_relative_parity_max=max(P),current_implicit_denom_min=min(den),outer_root_abs_slope_min_uA_per_V=min(root),derivative_tests=reports,gate=bool(reports[-1]['valid']==150 and reports[-1]['within_absolute_or_2percent']>=143),mc_calls=0,candidate_changes=0)
print(json.dumps(summary,indent=2,allow_nan=False))
