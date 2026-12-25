"""Fixed private six prior roots, exact model-proxy transfer, no new search."""
from pathlib import Path
import sys,types,json,hashlib,numpy as np
P=Path(__file__).resolve().parent
if P.name!='practical':P=P.parent/'practical'
sys.path[:0]=[str(P),str(P.parent/'latent_kernel')]
import smooth_leakage_circuit_model as sm
import hybrid_circuit_model as hm
base=sm.fit_model('kit_area');hybrid=hm.fit_model('kit_area')
src=(P/'conditional_logic.py').read_bytes();assert hashlib.sha256(src).hexdigest()=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286'
real=sys.modules['circuit_model'];shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:base;sys.modules['circuit_model']=shim
ns={'__name__':'fixed_replay','__file__':str(P/'conditional_logic.py')}
try:exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
finally:sys.modules['circuit_model']=real
c=ns['c'];keys=ns['keys'];bounds=ns['bounds'];shape=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);shape=shape[c.process_ok({k:shape[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')})];assert len(shape)==125
points=json.loads((P.parent/'rare'/'private_points.json').read_text());assert len(points)==6 and [p['class'] for p in points]==['A']*3+['B']*3
x=np.vstack([shape[p['index']] for p in points]);v=np.array([p['Vth0'] for p in points]);cls=np.array([p['class'] for p in points]);slim=np.where(cls=='A',.75,.35);dlim=np.where(cls=='A',6.60,6.85);support=ns['support'](x);assert (support<=slim).all()
for t,w in [('n','Wn'),('p','Wp')]:
 d=ns['shape_dict'](x,v,w,False);a=base(d,t);b=hybrid(d,t);assert all(np.array_equal(a[k],b[k]) for k in sm.CP_KEYS if k!='Vt0')
res={};q4096=ns['norm_sob'](12,271208)
for md,model in [('B',base),('B_RBF',hybrid)]:
 ns['model']=model;D=ns['delay'](x,v);rec={}
 for cap,C,delta in [('stressed',3e-9/1.35,.001090908),('raw',3e-9,.01)]:
  ns['leakcap']=C;R=np.stack([ns['risk'](x,v,ns['q1024']),ns['risk'](x,v,q4096)])
  rec[cap]={k:dict(q1024=R[0,cls==k].tolist(),q4096=R[1,cls==k].tolist(),both_pass=int(np.all(R[:,cls==k]<=delta,axis=0).sum()),both_pass_and_speed=int((np.all(R[:,cls==k]<=delta,axis=0)&(D[cls==k]<=dlim[cls==k])).sum())) for k in 'AB'}
 ns['leakcap']=3e-9/1.35
 res[md]={'delay':{k:D[cls==k].tolist() for k in 'AB'},'speed_pass':int((D<=dlim).sum()),'support_pass':int((support<=slim).sum()),'risk':rec}
print(json.dumps(res,indent=2,allow_nan=False))
