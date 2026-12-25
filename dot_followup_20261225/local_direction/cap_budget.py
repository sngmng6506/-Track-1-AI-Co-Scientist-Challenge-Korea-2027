"""Fixed grid risk-qualified threshold then ideal side-cap-only delay diagnostic."""
import sys,types,json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
from smooth_leakage_circuit_model import fit_model
model=fit_model('kit_area');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile((P/'conditional_logic.py').read_text(),str(P/'conditional_logic.py'),'exec'),ns)
c=ns['c'];k=ns['keys'];bd=ns['bounds'];x=qmc.scale(qmc.Sobol(len(k),scramble=True,seed=271204).random_base2(7),bd[:,0],bd[:,1]);x=x[c.process_ok({a:x[:,k.index(a)] for a in k if a not in ('Wn','Wp')})];assert len(x)==125
pts=json.load(open(HERE.parent/'rare'/'private_points.json'));assert len(pts)==6
xx=x[[int(p['index']) for p in pts]];V0=np.array([float(p['Vth0']) for p in pts]);classes=np.array([p['class'] for p in pts]);sig=ns['sig'];d=ns['delta']
grid=np.linspace(.25,.5,17);out=[]
for j in range(6):
 vg=grid[grid>=V0[j]];assert len(vg);shape=np.repeat(xx[j:j+1],len(vg),axis=0)
 rk=ns['risk'](shape,vg,ns['q1024']);p= np.flatnonzero(rk<=d)
 entry={'class':classes[j],'grid_count':len(vg),'risk_min1024':float(rk.min()),'count1024pass':len(p)}
 if not len(p):entry['status']='no_fixed_risk_grid_pass';out.append(entry);print('POINT',j,entry,flush=True);continue
 v=vg[p[0]];risk=float(ns['risk'](xx[j:j+1],np.array([v]),ns['norm_sob'](12,271208))[0]);entry['fine_risk']=float(rk[p[0]]);entry['independent_risk']=risk
 if risk>d:entry['status']='independent_fail';out.append(entry);print('POINT',j,entry,flush=True);continue
 aa=np.zeros((13,6));aa[1::2]=.1*np.eye(6);aa[2::2]=-.1*np.eye(6);z={key:(aa[:,i]*sig[i])[None,:] for i,key in enumerate(['dLg','dTsh','dW','dTis'])}
 n=model(ns['shape_dict'](xx[j:j+1],np.array([v]),'Wn'),'n',{**z,'dVt':aa[:,4][None,:]*sig[4]});p=model(ns['shape_dict'](xx[j:j+1],np.array([v]),'Wp'),'p',{**z,'dVt':aa[:,5][None,:]*sig[4]})
 dd=[]
 for scale in (1.,.95,.90,.75,.50,0.):
  mn={**n,'Cside':n['Cside']*scale};mp={**p,'Cside':p['Cside']*scale};tt=c.logic_metrics(mn,mp)['tpd'];assert np.isfinite(tt).all() and (tt>0).all()
  l=np.log(tt);grad=(l[:,1::2]-l[:,2::2])/.2;delay=float(np.exp(l[:,0]+ns['z99']*np.linalg.norm(grad,axis=1))[0]*1e12);dd.append({'side_scale':scale,'delay_proxy_ps':delay,'delay_pass':delay<=(6.60 if classes[j]=='A' else 6.85)})
 assert abs(dd[0]['delay_proxy_ps']-ns['delay'](xx[j:j+1],np.array([v]))[0])<1e-9
 entry.update(status='risk_point_estimates_pass_diagnostic_only',support_pass=bool(ns['support'](xx[j:j+1])[0]<=(.75 if classes[j]=='A' else .35)),side_cap_study=dd);out.append(entry);print('POINT',j,entry,flush=True)
(HERE/'cap_budget_aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2));print('SUMMARY',json.dumps(out,allow_nan=False),flush=True)
