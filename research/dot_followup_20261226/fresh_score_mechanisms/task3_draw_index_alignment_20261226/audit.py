"""Observed-only cross-group sample-index alignment; no new simulator/model.
Reads only authorized MC train data and emits aggregate metrics, no row values.
Replay of the independent predeclared diagnostic; fixed groups/folds and RNG.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def stats(z):
    m,n,_=z.shape
    return ((m*np.mean(np.mean(z,axis=0)**2,axis=0)-1)/(m-1),
            np.linalg.eigvalsh(np.einsum('gsk,gtk->kst',z,z)/(m*n))[:,-1])

def audit(data):
    rng=np.random.default_rng(202612261353)
    m,n,R=80,40,1999
    results={}
    for p in 'np':
        f=pd.read_csv(data/f'mc_train_{p}_inputs.csv')
        s=pd.read_csv(data/f'mc_samples_train_{p}.csv')
        assert len(f)==80 and f.design_id.is_unique and len(s)==3200
        assert not s.duplicated(['design_id','sample']).any() and set(f.design_id)==set(s.design_id)
        assert all(np.array_equal(np.sort(x['sample']),np.arange(40)) for _,x in s.groupby('design_id'))
        y=np.stack([s.pivot(index='design_id',columns='sample',values=k).loc[f.design_id].to_numpy() for k in ('Vtsat','log10_Ion')],axis=2)
        assert np.isfinite(y).all() and (y.std(1)>0).all()
        z=(y-y.mean(1,keepdims=True))/y.std(1,keepdims=True)
        h=f.design_id.map(lambda a:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(a)).encode()).hexdigest())
        fold=np.empty(m,int);fold[np.argsort(h.to_numpy())]=np.arange(m)%4
        assert (np.bincount(fold)==20).all()
        mc,top=stats(z)
        null=np.array([stats(np.take_along_axis(z,np.argsort(rng.random((m,n)),axis=1)[:,:,None],axis=1)) for _ in range(R)])
        pv=(1+(null[:,0]>=mc).sum(0))/(R+1)
        pe=(1+(null[:,1]>=top).sum(0))/(R+1)
        r2=[];proj=[]
        for j in range(4):
            a=z[fold!=j];b=z[fold==j]
            r2.append(1-np.mean((b-a.mean(0)[None,:,:])**2,axis=(0,1)))
            proj.append([float(np.mean(np.sum((b[:,:,k]@np.linalg.svd(a[:,:,k],full_matrices=False)[2][:5].T)**2,axis=1))/n) for k in range(2)])
        r2=np.array(r2);proj=np.array(proj)
        gate=(mc>=.1)&(pv<=.0125)&(r2.mean(0)>=.05)&((r2>0).sum(0)>=3)
        eiggate=(top>=.2)&(pe<=.00625)&(proj.mean(0)>5/39+.1)
        results[p]={k:np.asarray(v).tolist() for k,v in dict(mean_aligned_correlation=mc,permutation_p=pv,spectral_top_energy=top,spectral_p=pe,null_spectral_q95=np.quantile(null[:,1],.95,axis=0),fold_r2=r2,mean_r2=r2.mean(0),fold_top5_energy=proj,mean_top5_energy=proj.mean(0),signed_gate=gate,spectral_gate=eiggate).items()}
    return dict(scope='Observed TRAIN draw-index alignment diagnostic; oracle within-group standardization only; no physical independence claim',groups=160,draws=6400,permutations_each_polarity=R,folds_each=4,results=results,model_calls=0,simulation_calls=0,guard_changed=False,status='STOP_NO_EXPLOITABLE_ALIGNMENT')

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
