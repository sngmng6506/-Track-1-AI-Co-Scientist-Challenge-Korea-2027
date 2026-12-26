import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('track1_in/extracted/2_참가자_스타터키트/data');s=json.loads((P/'spec.json').read_text());keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W'];lo,hi=np.array([s['bounds'][k] for k in keys]).T;step=np.array([1,.5,1,1,1,.2,.05,2.5]);D=[(k,g) for k in range(7) for g in [-1,1]]
def legal(x):return ((x>=lo)&(x<=hi)).all(-1)&(s['irds']['CPP_nm']-x[...,0]-2*x[...,3]-2>=s['process_rules']['min_contact_length_nm'])
def basis(x,m,sd,qmu,qsd,q):
 z=(x-m)/sd;M=np.c_[np.ones(len(x)),z];return np.c_[M,(z*z-qmu)/qsd] if q else M
F={};I={};S={}
for p,wb in [('n',(19,23)),('p',(15,17))]:
 f=pd.read_csv(P/f'device_train_{p}.csv',usecols=['design_id',*keys]);f=f.loc[legal(f[keys].to_numpy())&f.W.between(*wb)].copy();x=f[keys].to_numpy();h=[hashlib.sha256(str(a).encode()).hexdigest() for a in f.design_id];fold=np.empty(len(f),int);fold[np.argsort(h)]=np.arange(len(f))%5;m=x.mean(0);sd=x.std(0);tree=cKDTree((x-m)/sd);q90=np.quantile(tree.query((x-m)/sd,k=2)[0][:,1],.9);F[p]=(f,x,fold,m,sd,tree,q90);a=[]
 for j in [-1,*range(5)]:
  xx=x[fold!=j];z=(xx-xx.mean(0))/xx.std(0);q=z*z;M=np.c_[np.ones(len(xx)),z];N=np.c_[M,(q-q.mean(0))/q.std(0)];a.append([len(xx),np.linalg.matrix_rank(M),np.linalg.matrix_rank(N),np.linalg.cond(M),np.linalg.cond(N),(xx.std(0)/step).min()])
 a=np.array(a);I[p]=dict(rows=len(f),min_rows=int(a[:,0].min()),min_ranks=a[:,1:3].min(0).tolist(),max_condition=a[:,3:5].max(0).tolist(),min_sd_step=float(a[:,5].min()));assert f.design_id.is_unique and I[p]['min_rows']>=80 and I[p]['min_ranks']==[9,17] and (a[:,3:5].max(0)<=[10,15]).all() and I[p]['min_sd_step']>=.2
n=F['n'][1];p=F['p'][1];imb=np.abs(n.mean(0)-p.mean(0))[:7]/np.r_[n,p].std(0)[:7];ql=np.maximum(np.quantile(n[:,:7],.1,0),np.quantile(p[:,:7],.1,0));qh=np.minimum(np.quantile(n[:,:7],.9,0),np.quantile(p[:,:7],.9,0));assert imb.max()<=.25 and (ql<qh).all();c=(ql+qh)/2
for k,g in D:
 v=c.copy();v[k]+=g*step[k];ok=((v>=ql)&(v<=qh)).all();nn=[]
 for p,(f,x,fold,m,sd,tree,q90) in F.items():
  u=np.r_[c,np.median(x[:,-1])];e=np.r_[v,u[-1]];ok=bool(ok and legal(u) and legal(e));nn.append(float(tree.query((np.array([u,e])-m)/sd,k=1)[0].max()/q90))
 S[f'{keys[k]}_{g:+d}']=dict(pass_support=bool(ok and max(nn)<=1),nn_q90_ratio=nn)
A={};cols=[f'Id_vg0.65_vd{v:.3f}' for v in np.linspace(0,.65,8)[1:7]]+['Id_vg0.325_vd0.650']
for p,(f,x,fold,m,sd,tree,q90) in F.items():
 y=pd.read_csv(P/f'device_train_{p}.csv',usecols=['design_id',*cols]).set_index('design_id').loc[f.design_id,cols].to_numpy();assert np.isfinite(y).all() and (y>0).all();y=np.log10(y);u=np.r_[c,np.median(x[:,-1])];end=np.stack([u+np.eye(8)[k]*g*step[k] for k,g in D]);rows=[]
 for j in [-1,*range(5)]:
  t=fold!=j;xx=x[t];m=xx.mean(0);sd=xx.std(0);z=(xx-m)/sd;qq=z*z;qm=qq.mean(0);qs=qq.std(0);rows.append([(basis(end,m,sd,qm,qs,q)-basis(u[None],m,sd,qm,qs,q))@np.linalg.lstsq(basis(xx,m,sd,qm,qs,q),y[t],rcond=None)[0] for q in [0,1]])
 A[p]=np.array(rows);assert np.allclose(A[p][:,0,::2,:]+A[p][:,0,1::2,:],0,atol=1e-14)
R={}
for i,(k,g) in enumerate(D):
 lab=f'{keys[k]}_{g:+d}'
 if not S[lab]['pass_support']:continue
 n=A['n'][:,:,i,1:5];p=A['p'][:,:,i,4:0:-1];lower=n.min((0,1))-p.max((0,1));upper=n.max((0,1))-p.min((0,1));assert np.allclose(lower,np.array([a-b for a in n.reshape(12,4) for b in p.reshape(12,4)]).min(0),rtol=0,atol=1e-15);read=A['n'][:,:,i,[6,0,1]].min((0,1));w=bool((lower>=.01).all());r=bool((read>=0).all());R[lab]=dict(full_diff_linear_quadratic=(n[0]-p[0]).tolist(),lower_all12=lower.tolist(),upper_all12=upper.tolist(),read_min_all12=read.tolist(),write_gate=w,read_gate=r,joint_gate=w and r)
print(json.dumps(dict(scope='observed role-band partial association only',inventory=I,max_imbalance=float(imb.max()),support=S,contrasts=R,counts={k:sum(v[k] for v in R.values()) for k in ['write_gate','read_gate','joint_gate']},model_calls=0,mc_calls=0,candidate_changed=False),indent=2,allow_nan=False))
