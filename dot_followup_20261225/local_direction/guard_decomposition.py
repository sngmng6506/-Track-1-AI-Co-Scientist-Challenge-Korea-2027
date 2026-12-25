"""Diagnostic of stressed/internal vs raw target on six frozen private points."""
import json,sys,types,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc,binom
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
from smooth_leakage_circuit_model import fit_model
model=fit_model('kit_area')
shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_text();ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
k=ns['keys'];b=ns['bounds'];c=ns['c'];x=qmc.scale(qmc.Sobol(len(k),scramble=True,seed=271204).random_base2(7),b[:,0],b[:,1]);x=x[c.process_ok({a:x[:,k.index(a)] for a in k if a not in ('Wn','Wp')})];assert len(x)==125
points=json.load(open(HERE.parent/'rare'/'private_points.json'));assert len(points)==6
xx=x[[int(p['index']) for p in points]];V=np.array([float(p['Vth0']) for p in points]);classes=np.array([p['class'] for p in points]);assert np.all((V>=.25)&(V<=.5))
delay=ns['delay'](xx,V);support=ns['support'](xx);assert np.all(delay<=np.where(classes=='A',6.60,6.85)) and np.all(support<=np.where(classes=='A',.75,.35))
out={};oldcap=ns['leakcap'];d=ns['delta'];assert oldcap==3e-9/1.35 and d==.001090908
for name,cap in [('stressed',oldcap),('raw',3e-9)]:
 ns['leakcap']=cap
 r1=ns['risk'](xx,V,ns['q1024']);r2=ns['risk'](xx,V,ns['norm_sob'](12,271208))
 out[name]={}
 for label in ('A','B'):
  m=classes==label;a=r1[m];b=r2[m];entry={'n':int(m.sum()),'fine_min':float(a.min()),'fine_max':float(a.max()),'high_min':float(b.min()),'high_max':float(b.max()),'hi_low_max_abs':float(np.max(abs(a-b)))}
  for lab,target in [('high_power',d),('nominal_one_percent',.01)]:
   entry[lab]={'fine_pass':int(np.sum(a<=target)),'high_pass':int(np.sum(b<=target)),'both_point_estimate_pass':int(np.sum((a<=target)&(b<=target)))}
  if name=='stressed':entry['illustrative_1000draw_max3_power_at_min_high']=float(binom.cdf(3,1000,b.min()))
  out[name][label]=entry
print(json.dumps(out,allow_nan=False,indent=2),flush=True)
(HERE/'guard_decomposition_aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2))
