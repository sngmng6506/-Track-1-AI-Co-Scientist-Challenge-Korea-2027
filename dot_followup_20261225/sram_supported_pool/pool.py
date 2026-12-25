import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
KIT=next((BASE/'track1_in/extracted').iterdir())
sys.path[:0]=[str(KIT),str(HERE.parent/'delivery')]
from mbcfet_kit.compact import DEV_KEYS,BOUNDS,process_ok,SPEC,S_SP,sram_area
KEYS=DEV_KEYS+['W']
AREAS=np.array([.025,.035,.05])
REF=SPEC['reference_sram']; A0=sram_area(REF['W_PU'],REF['W_PD'],REF['W_PG'])
WIDTH_N=(REF['W_PU']+max(REF['W_PD'],REF['W_PG'])+1.5*S_SP)*(1-AREAS)-15.-1.5*S_SP
assert np.allclose(WIDTH_N,[21.975,21.165,19.95],rtol=0,atol=1e-12)
assert np.all(np.r_[WIDTH_N,15.]>=BOUNDS['W'][0]) and np.all(np.r_[WIDTH_N,15.]<=BOUNDS['W'][1])
def transform(x):
    x=np.array(x,float,copy=True); j=[0,1,2,3,4]+([7] if x.shape[1]==8 else []); assert (x[:,j]>0).all()
    x[:,j]=np.log(x[:,j]);return x
def setup_nn():
    raw={p:pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=KEYS)[KEYS].to_numpy(float) for p in 'np'}
    assert all(a.shape==(1200,8) and np.isfinite(a).all() for a in raw.values())
    params={}
    for p,d in raw.items():
        f=transform(d); mu=f.mean(0);sd=f.std(0);assert (sd>0).all()
        t=(f-mu)/sd;dist=cdist(t,t);np.fill_diagonal(dist,np.inf);q90=float(np.quantile(dist.min(1),.9));assert q90>0
        params[p]=(mu,sd,t,q90)
    return raw,params
def nn_ratio(x,w,p,params):
    mu,sd,t,q=params[p]
    z=(transform(np.c_[x,np.broadcast_to(w,len(x))])-mu)/sd
    return np.concatenate([cdist(z[i:i+512],t).min(1)/q for i in range(0,len(z),512)])
def valid_geometry(x):
    box=np.array([BOUNDS[k] for k in DEV_KEYS])
    bounds=np.logical_and(x>=box[:,0],x<=box[:,1]).all(1)
    proc=process_ok(dict(zip(DEV_KEYS,x.T)))
    return bounds,proc
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def generate():
    raw,params=setup_nn();x=np.unique(np.concatenate([d[:,:7] for d in raw.values()]),axis=0)
    ct={'unique_input_geometries':len(x)}
    b,p=valid_geometry(x);x=x[b&p];ct['legal']=len(x)
    # reconstruct old 32 Sobol geometries by geometry alone; no label or outcomes
    from scipy.stats import qmc
    domain=np.array([BOUNDS[k] for k in DEV_KEYS]);old=qmc.scale(qmc.Sobol(len(DEV_KEYS),scramble=True,seed=271205).random_base2(5),domain[:,0],domain[:,1])
    overlap=(x[:,None,:]==old[None,:,:]).all(2).any(1);x=x[~overlap];ct['old_exact_overlap_excluded']=int(overlap.sum())
    ratios=np.c_[[nn_ratio(x,w,'n',params) for w in WIDTH_N]].T if False else np.column_stack([nn_ratio(x,w,'n',params) for w in WIDTH_N]+[nn_ratio(x,15,'p',params)])
    good=(ratios<=1+1e-12).all(1);x=x[good];ratios=ratios[good];ct['both_supported_for_all_area_widths']=len(x)
    h=[hashlib.sha256(b'ASK2027-sram-pool-v1'+np.ascontiguousarray(row,dtype='<f8').tobytes()).hexdigest() for row in x];order=np.argsort(h);x=x[order];ratios=ratios[order]
    T=transform(x);Z=(T-T.mean(0))/T.std(0);assert np.isfinite(Z).all()
    n=min(64,len(x));picked=[];unused=np.ones(len(x),bool);dm=np.full(len(x),np.inf)
    for i in range(n):
        j=int(np.argmax(np.where(unused,dm,-np.inf)));assert unused[j];picked.append(j);unused[j]=False
        dm=np.minimum(dm,np.linalg.norm(Z-Z[j],axis=1))
    X=x[picked];nr=ratios[picked];D=cdist(Z[picked],Z[picked]);np.fill_diagonal(D,np.inf)
    ct['selected']=len(X)
    out={'scope':'input-only prior-locked pool; no label or circuit output read','pool_counts':ct,'q90':{p:params[p][-1] for p in 'np'},'selected_max_nn_ratio_n_each_area_p':nr.max(0).tolist(),'selected_nearest_pairwise_distance_standardized':np.quantile(D.min(1),[0,.5,1]).tolist(),'pool_sha256_numeric_bytes':digest(X),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest()}
    return X,out
if __name__=='__main__':
    x,out=generate();np.savez(HERE/'private_pool.npz',x=x,keys=np.asarray(DEV_KEYS));(HERE/'pool_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
