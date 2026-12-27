"""Synthetic analytic functions only; sequential mathematical-admissibility gate."""
import json,time,math,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
rng=np.random.default_rng(60421)
TOL=.04; ABST=.06; FP=.30; FN=.10; COST=.007
ORD=(2,3,4); FAM=('exp','sin','rat','poly')
FAC=[math.factorial(i) for i in range(10)]
# Tanh derivative polynomial recurrence in exact integer coefficients; low-order closed form.
TP=[np.array([0.,1.])]
for k in range(5):
 p=TP[-1];dp=p[1:]*np.arange(1,len(p));v=np.zeros(len(dp)+2);v[:len(dp)]+=dp;v[2:]-=dp;TP.append(v)
TMAX=[sum(abs(p)) for p in TP]
def coeff(meta,k):
 f,a,b,ph,d,q=meta
 if k==0:return d
 if f=='exp':return a*b**k/FAC[k]
 if f=='sin':return a*b**k*math.sin(ph+k*math.pi/2)/FAC[k]
 if f=='rat':return a*b**k
 if f=='poly':return q[k]
 return a*b**k*np.polynomial.polynomial.polyval(math.tanh(ph),TP[k])/FAC[k]
def target(meta,z):
 f,a,b,ph,d,q=meta
 if f=='exp':return d+a*math.expm1(b*z)
 if f=='sin':return d+a*(math.sin(ph+b*z)-math.sin(ph))
 if f=='rat':return d+a*(1/(1-b*z)-1)
 if f=='poly':return d+sum(q[k]*z**k for k in range(1,6))
 return d+a*(math.tanh(ph+b*z)-math.tanh(ph))
def bound(meta,z,n):
 f,a,b,ph,d,q=meta;m=n+1;r=abs(z)
 if f=='exp':M=abs(a*b**m)*math.exp(max(0.,b*z))
 elif f=='sin':M=abs(a*b**m)
 elif f=='rat':
  den=min(1.,1-b*z);assert den>0;M=abs(a)*FAC[m]*abs(b)**m/den**(m+1)
 elif f=='poly':M=.8*sum(FAC[k]/FAC[k-m]*r**(k-m)for k in range(m,6))
 else:M=abs(a*b**m)*TMAX[m]
 return M*r**m/FAC[m]*(1+1e-12)+1e-12
def admiss(p,r,valid):
 return valid and r<=TOL and (p+r<=0 or p-r>0)
def make_feat(z,c0,c1z,c2z,p,term,b,n,valid):
 return np.array([z,abs(z),c0,c1z,c2z,p,abs(p),term,math.log1p(b),abs(p)-b,n-2,float(valid)])
def build(n,fs):
 records=[]
 for i in range(n):
  f=fs[i%len(fs)];a=rng.uniform(.4,1.2)*rng.choice([-1.,1.]);b=rng.uniform(.4,1.7)*rng.choice([-1.,1.]);ph=rng.uniform(-1.1,1.1);d=rng.uniform(-.45,.45);q=rng.uniform(-.8,.8,6)
  if f=='rat':b*=.5
  m=(f,a,b,ph,d,q)
  for z in rng.uniform(-.95,.95,3):records.append((m,float(z),i))
 return records
tr=build(1800,FAM);held=build(800,FAM);ood=build(800,('tanh',))
def dataset(rows,valid=True):
 x=[];ps=[];bs=[];ys=[];aa=[]
 for m,z,g in rows:
  c=[coeff(m,k)*z**k for k in range(5)];p=[sum(c[:n+1]) for n in ORD];b=[bound(m,z,n) if valid else 0 for n in ORD]
  y=target(m,z)
  x.append([make_feat(z,c[0],c[1],c[2],pi,c[n],bi,n,valid) for n,pi,bi in zip(ORD,p,b)]);ps.append(p);bs.append(b);ys.append(y);aa.append([admiss(pi,bi,valid)for pi,bi in zip(p,b)])
 x,ps,bs,ys,aa=map(np.array,(x,ps,bs,ys,aa))
 assert np.isfinite(x).all()
 if valid:assert np.all(np.abs(ps-ys[:,None])<=bs), 'analytic remainder failure'
 return x,ps,bs,ys,aa
train=dataset(tr);tests={'held':dataset(held),'unseen_tanh':dataset(ood),'no_certificate_metadata':dataset(ood,False)}
mu=train[0].reshape(-1,12).mean(0);sd=train[0].reshape(-1,12).std(0);sd=np.where(sd>1e-12,sd,1.)
def soft(z,mask):
 zz=np.where(mask,z,-1e9);v=np.exp(zz-zz.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def masks(a,hard):
 m=np.ones((len(a),3,3),bool);m[:,2,1]=False
 if hard:m[:,:,0]=a
 return m
def fit(hard):
 rs=np.random.default_rng(714);params=[rs.normal(0,.25,(12,8)),np.zeros(8),rs.normal(0,.04,(8,3)),np.zeros(3)]
 m=[np.zeros_like(t)for t in params];v=[t.copy()for t in m]
 x,p,b,y,a=train;y=y[:,None]
 e=abs(p-y)+FP*((p<=0)&(y>0))+FN*((p>0)&(y<=0))
 for t in range(1,501):
  ix=rs.integers(len(x),size=384);u=(x[ix]-mu)/sd;u=u.reshape(-1,12);h=np.tanh(u@params[0]+params[1]);z=(h@params[2]+params[3]).reshape(-1,3,3);pr=soft(z,masks(a[ix],hard))
  loss=np.zeros_like(pr);loss[:,:,0]=e[ix];loss[:,:,2]=ABST
  val=np.zeros(pr.shape[:2]);reach=np.ones_like(val)
  for k in reversed(range(3)):
   if k<2:loss[:,k,1]=COST+val[:,k+1]
   val[:,k]=(pr[:,k]*loss[:,k]).sum(-1)
  reach[:,1]=pr[:,0,1];reach[:,2]=reach[:,1]*pr[:,1,1]
  dz=(reach[:,:,None]*pr*(loss-val[:,:,None])/len(ix)).reshape(-1,3)
  dh=(dz@params[2].T)*(1-h*h)
  grad=[u.T@dh+1e-4*params[0],dh.sum(0),h.T@dz+1e-4*params[2],dz.sum(0)]
  for k,g in enumerate(grad):
   m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g;params[k]-=.008*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
 return params
def decide(model,x,hard,ok,k):
 w,a,v,b=model;z=np.tanh((x-mu)/sd@w+a)@v+b;mask=np.array([ok if hard else True,k<4,True])
 return int(np.argmax(np.where(mask,z,-np.inf)))
def evaluate_row(row,policy,model,valid):
 m,z,_=row
 if not valid and policy in ('masked','greedy','guarded_T4'):
  return 0,0.,0,0,0,False
 c=[coeff(m,k)*z**k for k in range(3)];p=sum(c);ncoef=3;nb=0;ng=0
 if policy in ('T4','guarded_T4'):
  for k in (3,4):p+=coeff(m,k)*z**k;ncoef+=1
  b=bound(m,z,4)if policy=='guarded_T4'else 0;nb+=int(policy=='guarded_T4');ok=admiss(p,b,valid) if policy=='guarded_T4'else False
  return (4 if policy=='T4' or ok else 0),p,ncoef,nb,ng,ok
 for n in ORD:
  if n>2:c.append(coeff(m,n)*z**n);p+=c[-1];ncoef+=1
  b=bound(m,z,n)if valid else 0.;nb+=int(valid);ok=admiss(p,b,valid)
  if policy=='greedy':a=0 if ok else (1 if n<4 else 2)
  else:
   x=make_feat(z,c[0],c[1],c[2],p,c[-1],b,n,valid);a=decide(model,x,policy=='masked',ok,n);ng+=1
  if a==0:return n,p,ncoef,nb,ng,ok
  if a==2:return 0,p,ncoef,nb,ng,False
 raise AssertionError('unreachable')
def offline(d,policy,model,valid):
 x,p,b,y,a=d;out=[]
 for i in range(len(y)):
  if not valid and policy in ('masked','greedy','guarded_T4'):out.append(0);continue
  if policy in ('T4','guarded_T4'):out.append(4 if policy=='T4'or a[i,2]else 0);continue
  for j,n in enumerate(ORD):
   k=(0 if a[i,j]else 1 if n<4 else 2) if policy=='greedy' else decide(model,x[i,j],policy=='masked',a[i,j],n)
   if k==0:out.append(n);break
   if k==2:out.append(0);break
 return np.array(out)
def run_policy(rows,d,policy,m,valid):
 rs=[];ms=[]
 for rep in range(4):
  t=time.perf_counter();rs=[evaluate_row(row,policy,m,valid)for row in rows];ms.append((time.perf_counter()-t)*1000)
 r=np.array(rs);o=r[:,0].astype(int);p=r[:,1];n=len(rows);y=d[3];acc=o>0;pas=acc&(p<=0);fs=pas&(y>0);fu=acc&(p>0)&(y<=0);e=abs(p-y)
 assert np.array_equal(o,offline(d,policy,m,valid)),'sequential replay decisions parity'
 j=np.nonzero(acc)[0];assert np.max(abs(p[j]-d[1][j,o[j]-2]),initial=0.)<=1e-14
 if policy in ('guarded_T4','greedy','masked'):assert not (fs|fu).any() and e[acc].max(initial=0)<=TOL and r[acc,5].all()
 base=dict(accepted=int(acc.sum()),coverage_pct=float(100*acc.mean()),predicted_safe=int(pas.sum()),false_safe_count=int(fs.sum()),false_safe_pct_all=float(100*fs.mean()),false_safe_pct_pred_safe=None if not pas.any()else float(100*fs.sum()/pas.sum()),wrong_sign_pct_accepted=None if not acc.any()else float(100*(fs|fu).sum()/acc.sum()),accepted_mae=None if not acc.any()else float(e[acc].mean()),accepted_max_abs_error=None if not acc.any()else float(e[acc].max()),accepted_certified=int((acc & r[:,5].astype(bool)).sum()),order_counts=[int(sum(o==k))for k in (0,*ORD)],mean_coeffs=float(r[:,2].mean()),mean_bounds=float(r[:,3].mean()),mean_gates=float(r[:,4].mean()),mean_proxy_work=float((.003*r[:,2]+.003*r[:,3]+.001*r[:,4]).mean()),mean_total_experimental_objective=float((acc*(e+FP*fs+FN*fu)+~acc*ABST+.003*r[:,2]+.003*r[:,3]+.001*r[:,4]).mean()),replay_ms_per_n_warm_median=float(np.median(ms[1:])))
 return base
def main():
 start=time.perf_counter();tt=time.perf_counter();models={'unmasked':fit(False),'masked':fit(True)};train_seconds=time.perf_counter()-tt
 report={'metadata':{'seed':60421,'train_groups':1800,'held_groups':800,'unseen_groups':800,'locations_per_group':3,'families_train':list(FAM),'family_ood':'tanh','accuracy_tolerance':TOL,'tanh_derivative_L1':TMAX,'train_seconds_two_models':train_seconds,'new_circuit_labels':0,'new_MC':0}}
 for name,d,rows,valid in [('held',tests['held'],held,True),('unseen_tanh',tests['unseen_tanh'],ood,True),('no_certificate_metadata',tests['no_certificate_metadata'],ood,False)]:
  report[name]={'rows':len(rows),'true_unsafe_count':int(sum(d[3]>0)),'analytic_checks':0 if not valid else 3*len(rows),'max_error_bound_ratio_per_n':None if not valid else (abs(d[1]-d[3][:,None])/d[2]).max(0).tolist(),'individual_order_certificate_coverage_pct':(100*d[4].mean(0)).tolist(),'policies':{}}
  for p in ('T4','guarded_T4','greedy','unmasked','masked'):
   report[name]['policies'][p]=run_policy(rows,d,p,models.get(p),valid)
 report['total_seconds']=time.perf_counter()-start
 print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()

