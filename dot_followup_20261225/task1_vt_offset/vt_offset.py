"""Threshold in volts minus input work-function, fixed residual; no true deployment."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit,r,c,need,summarize,gates,pooled
def main():
    ref=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())
    cells={};qq={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        masks={v:r.split(d,v)for v in ('lowW','joint','random')}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for label,h in masks.items():
            name=p+'_'+label;tr=d.loc[~h];te=d.loc[h].sort_values('design_id')
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))))
            arms,diag,errors=fit(tr,te,cols);need(set(arms)=={'B','B_RBF'} and not errors)
            xsc=StandardScaler().fit(r.feature_raw(tr));x=xsc.transform(r.feature_raw(tr));xh=xsc.transform(r.feature_raw(te));pol=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(pol.transform(x));X=sp.transform(pol.transform(x));Xh=sp.transform(pol.transform(xh))
            z,_=c.recover(tr,cols);v=np.exp(z[:,0])-tr.Vth0.to_numpy()
            sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(X,t)
            trend=ridge.predict(Xh).reshape(-1,1);e=t-ridge.predict(X).reshape(-1,1);dist=pdist(x);ell=np.median(dist[dist>0])
            K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001;sol=cho_solve(cho_factor(K),e);cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))@sol
            record={'train':len(tr),'held':len(te),'models':{},'errors':{},'gates':{}};sh=r.shares(tr)
            for arm,(cp,f) in arms.items():
                m,qq[(name,arm)]=summarize(tr,te,cols,f);record['models'][arm]=m
                need(max(abs(m[k]-ref['cells'][name]['models'][arm][k])for k in ('IV','CV','composite','p95_Ioff'))<1e-10,'baseline mismatch')
            base=arms['B_RBF'][0]
            for arm,zp in [('offset_cubic',trend),('offset_RBF',trend+cor)]:
                vt=te.Vth0.to_numpy()+sy.inverse_transform(zp).ravel()
                if not(np.isfinite(vt).all() and (vt>1e-9).all() and (vt<2.).all()):
                    record['errors'][arm]='HOLD strict threshold domain';continue
                cp=base.copy();cp[:,0]=np.log(vt);need(np.array_equal(cp[:,1:],base[:,1:]));f=r.forward(cp,te.W.to_numpy(),sh)
                m,qq[(name,arm)]=summarize(tr,te,cols,f);record['models'][arm]=m
                record['gates'][arm]={'vs_B':gates(m,record['models']['B']),'vs_B_RBF':gates(m,record['models']['B_RBF'])}
            cells[name]=record
    complete=all(len(v['models'])==4 for v in cells.values())
    ag={arm:pooled(cells,list(cells),qq,arm)for arm in ('B','B_RBF','offset_cubic','offset_RBF')}if complete else {}
    out={'scope':'ten fixed reused nominal TRAIN views, threshold offset hypothesis no official score','cells':cells,'aggregate':ag,'complete':complete}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(ag,indent=2,allow_nan=False))
if __name__=='__main__':main()
