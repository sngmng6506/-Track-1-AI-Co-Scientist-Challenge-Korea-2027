"""Defensive mixture randomized-Sobol comparison at private frozen speed-bound points.
No geometry expansion; no valid risk confidence guarantee, no candidate output.
"""
import argparse,sys,types,time,json
from pathlib import Path
import numpy as np
from scipy.stats import qmc,norm
from scipy.special import expit
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
def main(path):
 from smooth_leakage_circuit_model import fit_model
 model=fit_model('kit_area')
 shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
 source=(P/'conditional_logic.py').read_text()
 assert source.count('return result.mean(1)')==1
 raw=source.replace('return result.mean(1)','return result')
 ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile(raw,str(P/'conditional_logic.py'),'exec'),ns)
 c=ns['c'];x=qmc.scale(qmc.Sobol(len(ns['keys']),scramble=True,seed=271204).random_base2(7),ns['bounds'][:,0],ns['bounds'][:,1]);x=x[c.process_ok({k:x[:,ns['keys'].index(k)] for k in ns['keys'] if k not in ('Wn','Wp')})]
 assert len(x)==125
 sig=ns['sig'];sd=ns['shape_dict'];f=ns['cond_batch'];target=ns['delta']
 points=json.load(open(path));assert 0<len(points)<=6
 results=[]
 for idx,point in enumerate(points):
  i=int(point['index']);v=float(point['Vth0']);assert 0<=i<len(x) and .25<=v<=.5
  xx=x[i:i+1];V=np.array([v])
  gnodes=np.vstack([.1*np.eye(5),-.1*np.eye(5)])*sig
  z={k:gnodes[:,j][None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis'])}
  nc=model(sd(xx,V,'Wn'),'n',{**z,'dVt':gnodes[:,4][None,:]});pc=model(sd(xx,V,'Wp'),'p',z)
  cur=c.ids(nc,0.,c.VDD)+c.ids(pc,0.,c.VDD)
  assert np.isfinite(cur).all() and (cur>0).all()
  gy=np.log(cur).ravel();grad=(gy[:5]-gy[5:])/.2;gn=float(np.linalg.norm(grad));mu=2.5*grad/gn if gn>0 else np.zeros(5)
  def nodes(m,seed):
   u=qmc.Sobol(5,scramble=True,seed=seed).random_base2(m);assert (u>0).all() and (u<1).all();return norm.ppf(u)
  acc={}
  for method in ('plain','mixture'):
   cs={}
   for m,s0 in ((8,271330),(10,271340)):
    rr=[];start=time.monotonic()
    for j in range(4):
     if method=='plain':Z=nodes(m,s0+j);w=np.ones(len(Z))
     else:
      Z=np.vstack([nodes(m-1,s0+j),nodes(m-1,s0+j+100)+mu])
      w=2*expit(-(Z@mu-.5*np.dot(mu,mu)))
     assert np.isfinite(Z).all() and np.isfinite(w).all() and (w>=0).all() and (w<=2).all()
     F=f(xx,V,Z*sig).ravel();assert F.shape==w.shape and np.isfinite(F).all() and (F>=0).all() and (F<=1).all()
     rr.append({'p':float(np.mean(w*F)),'weight_mean':float(w.mean()),'weight_ess':float(w.sum()**2/np.sum(w*w)),'node_count':len(Z)})
    cs[str(2**m)]={'replicates':rr,'mean':float(np.mean([k['p'] for k in rr])),'range':float(np.ptp([k['p'] for k in rr])),'seconds':time.monotonic()-start}
   acc[method]=cs
  results.append({'opaque_point':idx,'class':point['class'],'gradient_norm':gn,'estimators':acc})
  print('POINT_COMPLETE',idx,acc,flush=True)
 summary={}
 for method in ('plain','mixture'):
  dif=[abs(y['estimators'][method]['256']['mean']-y['estimators'][method]['1024']['mean']) for y in results];spread=[y['estimators'][method]['1024']['range'] for y in results]
  summary[method]={'mean_low_high_gap':float(np.mean(dif)),'max_low_high_gap':float(np.max(dif)),'max_high_rep_range':float(np.max(spread))}
 gate=summary['mixture']['mean_low_high_gap']<=.7*summary['plain']['mean_low_high_gap'] and summary['mixture']['max_high_rep_range']<=summary['plain']['max_high_rep_range']
 print('SUMMARY',json.dumps({'target':target,'integrators':summary,'diagnostic_gate':bool(gate)},allow_nan=False),flush=True)
 (HERE/'importance_aggregate.json').write_text(json.dumps({'results':results,'summary':summary,'diagnostic_gate':bool(gate)},indent=2,allow_nan=False))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('private_points_json');main(ap.parse_args().private_points_json)
