"""Order4 mathematical feature ablation (not circuit data)."""
import math,json,time
from pathlib import Path
import numpy as np
ORDER=('T2','T3','T4','P11','P22','P31')
FAM=('exp','sin','rat','poly')
FAC=[math.factorial(k)for k in range(8)]
TP=[np.array([0.,1.])]
for k in range(4):
 p=TP[-1];dp=p[1:]*np.arange(1,len(p));v=np.zeros(len(dp)+2);v[:len(dp)]+=dp;v[2:]-=dp;TP.append(v)
def samples(n,fams,seed,shift=False):
 rng=np.random.default_rng(seed);X=[];P=[];Y=[];F=[];G=[];V=[];R=[]
 for i in range(n):
  f=fams[i%len(fams)];a=rng.uniform(.35,1.2)*rng.choice([-1,1]);b=rng.uniform(*( (1.4,2.2)if shift else (.3,1.25)))*rng.choice([-1,1]);d=rng.uniform(-.45,.45);ph=rng.uniform(-1.1,1.1)
  q=rng.uniform(-.9 if shift else -.6,.9 if shift else .6,7)
  if f=='exp':c=[a*b**k/FAC[k]for k in range(5)];fn=lambda z:d+a*math.expm1(b*z)
  elif f=='sin':c=[a*b**k*math.sin(ph+k*math.pi/2)/FAC[k]for k in range(5)];fn=lambda z:d+a*(math.sin(ph+b*z)-math.sin(ph))
  elif f=='rat':
   b*=.4;c=[a*b**k for k in range(5)];fn=lambda z:d+a*(1/(1-b*z)-1)
  elif f=='poly':c=q[:5].tolist();fn=lambda z:d+sum(q[k]*z**k for k in range(1,7))
  elif f=='tanh':c=[a*b**k*np.polynomial.polynomial.polyval(math.tanh(ph),TP[k])/FAC[k]for k in range(5)];fn=lambda z:d+a*(math.tanh(ph+b*z)-math.tanh(ph))
  elif f=='log1p':
   b*=.55;c=[d]+[a*(-1)**(k+1)*b**k/k for k in range(1,5)];fn=lambda z:d+a*math.log1p(b*z)
  else:
   c=[a*math.exp(-ph*ph)]
   for k in range(1,5):c.append((-2*ph*b*c[-1]-(2*b*b*c[-2]if k>=2 else 0.))/k)
   fn=lambda z:d+a*(math.exp(-(ph+b*z)**2)-math.exp(-ph**2))
  c[0]=d
  z=rng.uniform(.72,.95,3)*rng.choice([-1,1],3)if shift else rng.uniform(-.65,.65,3)
  for v in z:
   feats,p,legal,rule=features(np.array(c),float(v));y=fn(float(v))
   X.append(feats);P.append(p);Y.append(y);F.append(f);G.append(i);V.append(legal);R.append(rule)
 return {k:np.array([x[k]for x in X])for k in X[0]},np.array(P),np.array(Y),np.array(F),np.array(G),np.array(V),np.array(R)
def pade(t,m,n):
 s=max(1e-15,max(abs(t[1:])));u=t/s;valid=True;q1=0.;q2=0.
 if n==1:
  if abs(t[m])>1e-12*s:q1=-t[m+1]/t[m]
  else:valid=False
 else:
  # Solve q1*u2+q2*u1=−u3, q1*u3+q2*u2=−u4.
  det=u[2]*u[2]-u[1]*u[3];scale=max(abs(u[1:4]))
  if abs(det)<=1e-8*scale*scale:valid=False
  else:q1=(-u[3]*u[2]+u[1]*u[4])/det;q2=(-u[2]*u[4]+u[3]*u[3])/det
 points=[1.,1+q1+q2]
 if q2>0 and 0<-q1/(2*q2)<1:
  v=-q1/(2*q2);points.append(1+q1*v+q2*v*v)
 margin=min(points)
 den=1+q1+q2
 valid=valid and np.isfinite([q1,q2,den,margin]).all() and margin>=.15
 # Nonconstant rational numerator using convolution over coefficients, t0 handled separately.
 p=t.sum()
 if valid:
  num=sum(t[k]+(q1*t[k-1]if k>=2 else 0.)+(q2*t[k-2]if k>=3 else 0.)for k in range(1,m+1))
  p=t[0]+num/den
  if not np.isfinite(p):valid=False;p=t.sum()
 return p,np.array([q1,q2,margin]),valid
def features(c,z):
 t=c*z**np.arange(5);scale=max(max(abs(t[1:])),1e-12)
 p11,h11,g11=pade(t,1,1);p22,h22,g22=pade(t,2,2);p31,h31,g31=pade(t,3,1)
 p=np.r_[np.cumsum(t)[2:],p11,p22,p31]
 low=np.r_[z,abs(z),c[:3],t[1:3],p[0]]
 raw=np.r_[low,c[3:5],t[3:5],p[2]]
 mag=np.log10(np.maximum(abs(t[1:]),1e-12))
 dec=np.r_[raw,t[1:]/scale,np.sign(t[1:]),mag,np.diff(mag)]
 # Rational consistency residuals from observed jet and P11 denominator, no higher terms.
 q1=h11[0];v=np.abs(np.array([t[2]+q1*t[1],t[3]+q1*t[2],t[4]+q1*t[3]]))/scale
 det=(t[2]*t[2]-t[1]*t[3])/scale**2
 shape=np.r_[dec,np.clip(np.r_[h11,h22,h31],-50,50),g11,g22,g31,np.clip(v,0,50),det]
 rule=3 if g11 and max(v)<=.001 else 4 if g22 and abs(p22-p[2])<=max(3*abs(t[4]),.001*scale)and abs(t[4])<=1.2*abs(t[3])else 2
 return {'LOW':low,'RAW4':raw,'DECAY':dec,'SHAPE':shape},p,np.array([g11,g22,g31]),rule
def soft(z):
 zz=np.exp(z-z.max(1,keepdims=True));return zz/zz.sum(1,keepdims=True)
def fit(X,E,hidden):
 mu=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-12,sd,1.)
 x=(X-mu)/sd;dim=x.shape[1];rs=np.random.default_rng(913)
 if hidden:params=[rs.normal(0,1/np.sqrt(dim),(dim,hidden)),np.zeros(hidden),rs.normal(0,.05,(hidden,6)),np.zeros(6)]
 else:params=[np.zeros((dim,6)),np.zeros(6)]
 m=[np.zeros_like(t)for t in params];v=[t.copy()for t in m]
 for i in range(1,651):
  ix=rs.integers(len(x),size=384);u=x[ix];L=E[ix]
  if hidden:h=np.tanh(u@params[0]+params[1]);z=h@params[2]+params[3]
  else:z=u@params[0]+params[1]
  prob=soft(z);dz=prob*(L-(prob*L).sum(1,keepdims=True))/len(ix)
  if hidden:
   dh=(dz@params[2].T)*(1-h*h);grad=[u.T@dh+1e-4*params[0],dh.sum(0),h.T@dz+1e-4*params[2],dz.sum(0)]
  else:grad=[u.T@dz+1e-4*params[0],dz.sum(0)]
  for j,g in enumerate(grad):
   m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g;params[j]-=.01*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
 assert all(np.isfinite(a).all()for a in params)
 def pred(X):
  x=(X-mu)/sd;z=np.tanh(x@params[0]+params[1])@params[2]+params[3]if hidden else x@params[0]+params[1];return z.argmax(1)
 return pred
def evaluate(d,models):
 xx,P,y,f,g,valid,rule=d;n=len(y);E=np.abs(P-y[:,None]);oracle=E.min(1)
 assert np.isfinite(E).all()
 pol={k:np.full(n,i,int)for i,k in enumerate(ORDER)};pol['rule']=rule;pol['oracle']=E.argmin(1)
 for name,(feature,model)in models.items():pol[name]=model(xx[feature])
 out={}
 for name,c in pol.items():
  e=E[np.arange(n),c];mf={k:float(e[f==k].mean())for k in np.unique(f)}
  rr=e-oracle
  out[name]={'mae':float(e.mean()),'p95':float(np.quantile(e,.95)),'max':float(e.max()),'by_family_mae':mf,'worst_family_mae':max(mf.values()),'oracle_regret':float(rr.mean()),'oracle_match_pct':float(100*(rr<=1e-8).mean()),'action_counts':np.bincount(c,minlength=6).tolist(),'selected_pade_guard_fallback_count':int(sum(not valid[j][a-3] for j,a in enumerate(c)if a>=3))}
 return {'rows':n,'groups':len(set(g)),'pade_guard_valid_pct':(100*valid.mean(0)).tolist(),'policies':out}
def main():
 t=time.perf_counter();train=samples(2400,FAM,90133);held=samples(800,FAM,41882);region=samples(800,FAM,41883,True);unseen=samples(900,('tanh','log1p','gaussian'),41884)
 x,p,y,f,g,v,r=train;e=abs(p-y[:,None]);assert np.isfinite(e).all()
 mods={};tic=time.perf_counter()
 for k in x:
  assert np.isfinite(x[k]).all()
  for h in (0,12):mods[f'{k}_'+('MLP'if h else 'linear')]=(k,fit(x[k],e,h))
 trtime=time.perf_counter()-tic
 # Identical known 4jet reciprocal vs its degree4 Taylor polynomial.
 c=.6**np.arange(5);z=.9;t0=1/(1-.6*z);t1=np.sum(c*z**np.arange(5));xf,pp,legal,_=features(c,z)
 witness={'r':.6,'z':z,'shared_order4_coefficients':c.tolist(),'true_rational':t0,'true_poly4':t1,'exact_target_gap':t0-t1,'worst_case_error_lower_bound_any_shared_prediction':(t0-t1)/2,'expert_predictions':dict(zip(ORDER,pp.tolist()))}
 report={'seed_train':90133,'groups_train':2400,'feature_dimensions':{k:v.shape[1]for k,v in x.items()},'experts':list(ORDER),'training_seconds_all_eight_models':trtime,'held':evaluate(held,mods),'region_shift':evaluate(region,mods),'unseen_families':evaluate(unseen,mods),'identical_jet_witness':witness,'elapsed_seconds':time.perf_counter()-t,'actual_circuit_data':0,'new_MC':0}
 print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()

