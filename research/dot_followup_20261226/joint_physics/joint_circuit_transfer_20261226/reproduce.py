"""Independent reconstruction of the reported fixed-candidate paired transfer.
No candidate rows or model parameters are saved. Requires authorized kit & owner CSVs.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
P=Path.cwd()/'track1_private';C=P/'nominal_shared_classical_20261226';OWN=P/'restored_integrated_owner_review'
sys.path.insert(0,str(C))
from baseline import r,c,curve_cols
from audit import task_features,kernel_task
from mbcfet_kit import compact as kit
from mbcfet_kit.variation import logic_mc,sram_mc,mean_minus_6sigma
GEO=r.GEO;SHIFT={'Lg':'dLg','Tsh':'dTsh','W':'dW','Tis':'dTis'}
AVT={'n':.0010160310669343523,'p':.0011252018542661868}
def prep(d):
 sx=StandardScaler().fit(r.feature_raw(d));x=sx.transform(r.feature_raw(d))
 po=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(po.transform(x));F=sp.transform(po.transform(x))
 dist=pdist(x);ell=float(np.median(dist[dist>0]))
 return sx,po,sp,x,F,ell
def gp(x,y,ell):return np.exp(-cdist(x,y,'sqeuclidean')/(2*ell**2))
def solve(K,e):
 K=K.copy();K.flat[::len(K)+1]+=.001
 return cho_solve(cho_factor(K,lower=True),e)
class Carrier:
 def __init__(self,ds,z,joint):
  self.joint=joint;self.share=[r.shares(d) for d in ds]
  if joint:
   sx,po,sp,x,F,ell=prep(pd.concat(ds,ignore_index=True));t=np.repeat([0,1],[len(d) for d in ds]);sc=[];Y=[];mu=[]
   for i,d in enumerate(ds):
    zz=z[i]-c.offset(d,True);zz[:,0]=np.exp(z[i][:,0])-d.Vth0.to_numpy();sy=StandardScaler().fit(zz);sc.append(sy);Y.append(sy.transform(zz));mm=F[t==i].mean(0);F[t==i]-=mm;mu.append(mm)
   Y=np.concatenate(Y);ft=task_features(F,t,.5);rd=Ridge(alpha=.1,fit_intercept=False).fit(ft,Y)
   e=Y[:,0]-rd.predict(ft)[:,0];sol=solve(kernel_task(gp(x,x,ell),t,t,.5),e)
   self.parts=(sx,po,sp,x,ell,t,sc,mu,rd,sol)
  else:
   self.parts=[]
   for d,zz in zip(ds,z):
    sx,po,sp,x,F,ell=prep(d);yz=zz-c.offset(d,True);sc=StandardScaler().fit(yz);rd=Ridge(alpha=.1).fit(F,sc.transform(yz));sy=StandardScaler().fit((np.exp(zz[:,0])-d.Vth0.to_numpy())[:,None]);y=sy.transform((np.exp(zz[:,0])-d.Vth0.to_numpy())[:,None]);off=Ridge(alpha=.1).fit(F,y);sol=solve(gp(x,x,ell),y-off.predict(F).reshape(-1,1));self.parts.append((sx,po,sp,x,ell,sc,rd,sy,off,sol))
 def predict(self,d,p):
  i='np'.index(p)
  if self.joint:
   sx,po,sp,x,ell,t,sc,mu,rd,sol=self.parts
   h=sx.transform(r.feature_raw(d));F=sp.transform(po.transform(h))-mu[i];tt=np.full(len(d),i);zz=rd.predict(task_features(F,tt,.5));zz[:,0]+=kernel_task(gp(h,x,ell),tt,t,.5)@sol;zz=sc[i].inverse_transform(zz);v=d.Vth0.to_numpy()+zz[:,0];zz[:,0]=np.log(v);zz+=c.offset(d,True)
  else:
   sx,po,sp,x,ell,sc,rd,sy,off,sol=self.parts[i]
   h=sx.transform(r.feature_raw(d));F=sp.transform(po.transform(h));zz=sc.inverse_transform(rd.predict(F))+c.offset(d,True);v=d.Vth0.to_numpy()+sy.inverse_transform(off.predict(F).reshape(-1,1)+gp(h,x,ell)@sol).ravel();zz[:,0]=np.log(v)
  assert np.all(np.isfinite(zz)) and np.all(v>0)
  return zz
 def __call__(self,d,p,var=None):
  v={} if var is None else var
  vals=[np.asarray(d[k],float)+np.asarray(v.get(SHIFT.get(k,''),0.),float) for k in GEO]+[np.asarray(v.get('dVt',0.),float),np.asarray(v.get('zvt',0.),float)]
  vals=np.broadcast_arrays(*vals);shape=vals[0].shape;q=pd.DataFrame(np.column_stack([a.ravel() for a in vals[:8]]),columns=GEO)
  cp=r.decode(self.predict(q,p),q.W.to_numpy(),self.share['np'.index(p)]);cp={k:np.asarray(a).reshape(shape) for k,a in cp.items()}
  area=(2*kit.NSH*(q.W.to_numpy()+q.Tsh.to_numpy())*q.Lg.to_numpy()*1e-6).reshape(shape);cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*AVT[p]/np.sqrt(area)
  assert all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in kit.CP_KEYS)
  return cp
def designs(f,task):
 ws=('Wn','Wp') if task==4 else ('W_PU','W_PD','W_PG')
 return [(dict((k,float(a[k])) for k in kit.DEV_KEYS),*[float(a[k]) for k in ws]) for _,a in f.iterrows()]
def main():
 for line in (OWN/'MANIFEST.sha256').read_text().splitlines():
  dig,name=line.split(maxsplit=1);assert hashlib.sha256((OWN/name).read_bytes()).hexdigest()==dig
 ds=[pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv') for p in 'np'];assert all(len(d)==1200 for d in ds)
 z=[c.recover(d,curve_cols(d))[0] for d in ds];models=[Carrier(ds,z,j) for j in (False,True)]
 d4=designs(pd.read_csv(OWN/'task4_stdcell.csv',float_precision='round_trip'),4);d5=designs(pd.read_csv(OWN/'task5_sram.csv',float_precision='round_trip'),5)
 ref=kit.SPEC['reference_logic'];d4.append((dict(kit.SPEC['reference_device'],Vth0=float(ref['Vth0'])),float(ref['Wn']),float(ref['Wp'])))
 ref5=kit.SPEC['reference_sram'];a0=kit.sram_area(ref5['W_PU'],ref5['W_PD'],ref5['W_PG']);area=np.array([100*(1-kit.sram_area(*d[1:])/a0) for d in d5])
 a4=[];a5=[]
 for m in models:
  p4=[];p5=[]
  for seed in (2026122611320,2026122611321):
   y=[logic_mc(m,*d,2000,np.random.default_rng(seed)) for d in d4]
   p4.append([[float(1e9*np.quantile(v['leak'],.99)),float(1e12*np.quantile(v['tpd'],.99))] for v in y])
  for seed in (2026122611322,2026122611323):
   y=[sram_mc(m,*d,2000,np.random.default_rng(seed)) for d in d5]
   p5.append([[float(1e3*mean_minus_6sigma(v['rm'])),float(1e3*mean_minus_6sigma(v['wm'])),float(1e6*np.median(v['iread']))] for v in y])
  a4.append(p4);a5.append(p5)
 a4=np.array(a4);a5=np.array(a5);L=a4[:,:,:5,0];D=a4[:,:,:5,1];G=100*(1-D/a4[:,:,5,1,None]);ok4=L<=3;ok5=(a5>=np.array([0,0,30])).all(-1);b4=np.where(ok4,G,-np.inf).max(2);b5=np.where(ok5,area,-np.inf).max(2)
 d4=a4[1,:,:5]-a4[0,:,:5];d5=a5[1]-a5[0]
 summary=dict(Task4=dict(best_per_tape_pct=b4.tolist(),raw_memberships=ok4.sum((1,2)).tolist(),delta_leak_p99_nA=[float(d4[:,:,0].min()),float(d4[:,:,0].max()),float(d4[:,:,0].mean())]),Task5=dict(best_area_pct=b5.tolist(),raw_memberships=ok5.sum((1,2)).tolist(),delta_mean=d5.mean((0,1)).tolist()))
 old=json.loads((Path(__file__).parent/'aggregate.json').read_text())
 assert np.allclose(b4,[old['Task4']['separate_best_per_tape_pct'],old['Task4']['joint_best_per_tape_pct']],rtol=0,atol=1e-9)
 assert np.allclose(summary['Task4']['delta_leak_p99_nA'],old['Task4']['delta_leak_p99_nA_min_max_mean'],rtol=0,atol=1e-9)
 assert np.allclose(d5.mean((0,1)),old['Task5']['delta_mean'],rtol=0,atol=1e-8)
 assert (b5==old['Task5']['best_area_pct_both'][0]).all() and ok4.sum()==20 and ok5.sum()==20
 print(json.dumps({'independent_reconstruction':True,'candidate_source_manifest_valid':True,'helper_calls':44,'summary':summary},indent=2))
if __name__=='__main__':main()
