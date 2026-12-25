"""Frozen Task4 endpoint reachability only; no risk inference, no new MC."""
import sys,types,time,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as a
adapter=a.fit_model('kit_area')
print('ADAPTER_SHA256',hashlib.sha256((P/'smooth_leakage_circuit_model.py').read_bytes()).hexdigest(),flush=True)
shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes();print('FROZEN_SOLVER_SHA256',hashlib.sha256(src).hexdigest(),flush=True)
ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
c=ns['c'];x=ns['qmc'].scale(ns['qmc'].Sobol(len(ns['keys']),scramble=True,seed=271204).random_base2(7),ns['bounds'][:,0],ns['bounds'][:,1]);x=x[c.process_ok({k:x[:,ns['keys'].index(k)] for k in ns['keys'] if k not in ('Wn','Wp')})];Z=ns['q256'];grid=np.linspace(.25,.5,17);t0=time.monotonic();assert len(x)==125 and len(grid)==17 and len(Z)==256
summary={};ctx={}
class Stop(Exception):pass
def diag(cp,log_target):
 target=np.power(10.,log_target)
 def off(vt):return c.ids(dict(cp,Vt0=np.full(len(target),vt)),0.,c.VDD)
 il=off(1e-9);ih=off(2.);L=np.log10(ih);H=np.log10(il)
 bad_log=(~np.isfinite(log_target))|(log_target<=L)|(log_target>=H)
 high=target>il;low=target<ih;equal_hi=target==il;equal_lo=target==ih;bad=(~np.isfinite(target))|(target<=0)|(~np.isfinite(il))|(~np.isfinite(ih));invalid=high|low|equal_hi|equal_lo|bad|bad_log
 mode,typ,v,i,nr,nz,mask=ctx['val']
 item=summary.setdefault((mode,typ),{'rows':0,'high':0,'low':0,'equal_hi':0,'equal_lo':0,'nonfinite':0,'bad_log':0,'invalid':0,'outside_invalid':0,'inside_invalid':0,'min_log_dist_L':None,'min_log_dist_H':None,'min_rel_gap_hi':None,'min_rel_gap_lo':None})
 for key,amount in [('rows',len(target)),('high',high.sum()),('low',low.sum()),('equal_hi',equal_hi.sum()),('equal_lo',equal_lo.sum()),('nonfinite',bad.sum()),('bad_log',bad_log.sum()),('invalid',invalid.sum()),('outside_invalid',(invalid.reshape(nr,nz)&mask).sum()),('inside_invalid',(invalid.reshape(nr,nz)&~mask).sum())]:item[key]+=int(amount)
 for key,values in [('min_log_dist_L',log_target-L),('min_log_dist_H',H-log_target),('min_rel_gap_hi',(il-target)/il),('min_rel_gap_lo',(target-ih)/ih)]:
  mn=float(np.min(values));item[key]=mn if item[key] is None else min(item[key],mn)
 raise Stop()
a.invert_cp=diag
for mode in ('nominal','q256'):
 for typ,w in [('n','Wn'),('p','Wp')]:
  for v in grid:
   for i in range(0,len(x),24):
    xx=x[i:i+24];nr=len(xx);nz=1 if mode=='nominal' else len(Z);mask=np.zeros((nr,nz),bool)
    if mode=='q256':
     for j,k in enumerate(['Lg','Tsh',w,'Tis']):
      lo,hi=c.BOUNDS['W' if k==w else k];vals=xx[:,ns['keys'].index(k)][:,None]+Z[:,j][None,:];mask |= (vals<lo)|(vals>hi)
    ctx['val']=(mode,typ,v,i,nr,nz,mask)
    d=ns['shape_dict'](xx,np.full(nr,v),w,expand=(mode=='q256'))
    var={k:Z[:,j][None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis'])} if mode=='q256' else {}
    if mode=='q256' and typ=='n':var['dVt']=Z[:,4][None,:]
    try:adapter(d,typ,var)
    except Stop:pass
    except Exception as e:
      print('HOLD_BEFORE_INVERSION',mode,typ,'grid_value',v,'batch_size',nr,'nodes',nz,'reason',str(e),'rows_checked',summary.get((mode,typ),{}).get('rows',0),flush=True);raise
    else:raise AssertionError('diagnostic must stop before inverse')
  print('BRACKET_AGG',mode,typ,summary[(mode,typ)],'seconds',round(time.monotonic()-t0,3),flush=True)
assert sum(v['rows'] for v in summary.values())==1092250
print('BRACKET_PASS_ALL',all(v['invalid']==0 for v in summary.values()),flush=True)
