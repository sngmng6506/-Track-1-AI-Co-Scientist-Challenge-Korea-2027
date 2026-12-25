"""Six prior opaque points: local finite-difference risk mechanism, private aggregates."""
import sys,types,json
from pathlib import Path
import numpy as np
from scipy.stats import qmc,norm
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
from smooth_leakage_circuit_model import fit_model
model=fit_model('kit_area');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile((P/'conditional_logic.py').read_text(),str(P/'conditional_logic.py'),'exec'),ns)
c=ns['c'];keys=ns['keys'];bounds=ns['bounds'];x=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);x=x[c.process_ok({k:x[:,keys.index(k)] for k in keys if k not in ('Wn','Wp')})];assert len(x)==125
pts=json.loads((P.parent/'rare'/'private_points.json').read_text());assert len(pts)==6 and len({(p['index'],p['Vth0']) for p in pts})==6
xx=x[[int(t['index']) for t in pts]];V=np.array([t['Vth0'] for t in pts]);sd=ns['shape_dict'];sig=ns['sig'];cap=ns['leakcap'];delta=ns['delta'];zstar=norm.isf(delta)
a=np.zeros((13,6));a[1::2]=.1*np.eye(6);a[2::2]=-.1*np.eye(6);z={k:(a[:,j]*sig[j])[None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis'])}
n=model(sd(xx,V,'Wn'),'n',{**z,'dVt':a[:,4][None,:]*sig[4]});p=model(sd(xx,V,'Wp'),'p',{**z,'dVt':a[:,5][None,:]*sig[4]});In=c.ids(n,0.,c.VDD);Ip=c.ids(p,0.,c.VDD);m=c.logic_metrics(n,p);L=.5*(In+Ip);T=m['tpd']
assert np.array_equal(L,m['leak']);assert all(w.shape==(6,13) and np.isfinite(w).all() and (w>0).all() for w in (In,Ip,L,T))
g=(np.log(L[:,1::2])-np.log(L[:,2::2]))/.2;d=(np.log(T[:,1::2])-np.log(T[:,2::2]))/.2;s=np.linalg.norm(g,axis=1);sT=np.linalg.norm(d,axis=1);shares=g*g/s[:,None]**2;gap=np.log(cap/L[:,0]);lin=norm.sf(gap/s)
risk=ns['risk'](xx,V,ns['norm_sob'](12,271208));risk1024=ns['risk'](xx,V,ns['q1024']);SDfactor=gap/(zstar*s);mean_reduction=-np.expm1(-np.maximum(0,zstar*s-gap));corr=(g*d).sum(1)/(s*sT);delayp99=T[:,0]*np.exp(norm.ppf(.99)*sT)*1e12;nfrac=In[:,0]/(In[:,0]+Ip[:,0])
out=dict(class_order=[t['class'] for t in pts],nominal_nA=(L[:,0]*1e9).tolist(),sigma_ln=s.tolist(),axis_shares=shares.tolist(),nfrac=nfrac.tolist(),g=g.tolist(),delay_grad=d.tolist(),lin=lin.tolist(),risk1024=risk1024.tolist(),risk4096=risk.tolist(),SDfactor=SDfactor.tolist(),nominal_reduction=mean_reduction.tolist(),corr=corr.tolist(),delayp99=delayp99.tolist())
print(json.dumps(out,allow_nan=False));(HERE/'local_variation_aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2))
