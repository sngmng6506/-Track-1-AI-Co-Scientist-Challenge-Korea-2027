"""Direct WAC score components on fixed matched pairs; proxy only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'wac_proxy_rank'),str(HERE.parent/'wac_secants'),str(HERE.parent/'wac_anchored')]
from wac_proxy_rank import results
from wac_anchored import b,c,GEO,KEYS
from wac_secants import STRATA,match

def main():
    prior=json.loads((HERE.parent/'wac_proxy_rank'/'aggregate.json').read_text());out={}
    for p in 'np':
        d0=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv',usecols=['design_id','wac']+GEO).sort_values('design_id').reset_index(drop=True)
        pairs={k:match(d0,*v)for k,v in STRATA.items()}
        hidx=np.unique(np.concatenate([np.r_[a,z]for a,z,o in pairs.values()if o['qualified']]))
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv').sort_values('design_id').reset_index(drop=True)
        assert np.array_equal(d0.design_id,d.design_id);h=np.zeros(len(d),bool);h[hidx]=True;t=~h
        cp=c.finalize({k:d[k].to_numpy() for k in KEYS},d.W.to_numpy())
        Y=np.column_stack([cp['Cint'],cp['Cside'],c.extract(cp)['Ieff']])
        target=np.log(Y);ref=c.logic_metrics(cp,cp)['tpd'][h]
        X=np.column_stack([b.feature_raw(d),d.wac.to_numpy()]);sx=StandardScaler().fit(X[t]);x=sx.transform(X)
        poly=PolynomialFeatures(3,include_bias=False).fit(x[t]);f=poly.transform(x);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
        sy=StandardScaler().fit(target[t]);ys=sy.transform(target[t]);ridge=Ridge(alpha=.1).fit(f[t],ys)
        yh=ridge.predict(f[h]);res=ys-ridge.predict(f[t])
        dist=pdist(x[t]);ell=float(np.median(dist[dist>0]))
        K=np.exp(-cdist(x[t],x[t],'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001
        sol=cho_solve(cho_factor(K),res);yh2=yh+np.exp(-cdist(x[h],x[t],'sqeuclidean')/(2*ell**2))@sol
        models={}
        for name,logz in [('component_ridge',yh),('component_RBF',yh2)]:
            z=np.exp(sy.inverse_transform(logz));assert (z>0).all() and np.isfinite(z).all()
            W=d.W.to_numpy()[h];Cj=.15e-18*(W+10.)
            CL=4.2*z[:,0]+16*z[:,1]+2*Cj+c.C_WIRE
            delay=CL*c.VDD/(2*z[:,2]);models[name]=delay
        # Formula parity with original CP evaluator on exact noisy CP inputs.
        Z=Y[h];W=d.W.to_numpy()[h];Cj=.15e-18*(W+10.);recon=(4.2*Z[:,0]+16*Z[:,1]+2*Cj+c.C_WIRE)*c.VDD/(2*Z[:,2])
        assert np.allclose(recon,ref,rtol=1e-14,atol=0)
        for name,(ia,ib,o)in pairs.items():
            if not o['qualified']:out[p+'_'+name]={'status':'ABSTAIN_INSUFFICIENT',**o};continue
            a,bb=np.searchsorted(hidx,ia),np.searchsorted(hidx,ib)
            m={k:results(ref,y,a,bb)for k,y in models.items()}
            z=prior['cells'][p+'_'+name]['models']['full'];g={}
            for k,v in m.items():
                g[k]={'regret':v['mean_two_choice_proxy_regret']<=z['mean_two_choice_proxy_regret'],
                      'delta':v['delta_mae']<=z['delta_mae'],
                      'sign':v['sign_hits']>=z['sign_hits'],'material':v['wrong_with_0p3pct_material_proxy_loss']<=z['wrong_with_0p3pct_material_proxy_loss']}
            out[p+'_'+name]={'status':'COMPLETE','pairs':len(a),'models':m,'full_anchor_reference':z,'gates':g}
    result={'scope':'paired supplied-noisy-CP self-polarity delay proxy only, no actual FO3 regret','cells':out}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
