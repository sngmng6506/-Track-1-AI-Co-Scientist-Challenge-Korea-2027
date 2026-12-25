"""Every nominal device held exactly once; no hidden data or selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit,compatibility,r,need
POS=np.r_[29:36,37:44]
def errors(y,z):
    return np.column_stack([abs(y[:,:28]-z[:,:28]).mean(1), (abs(y[:,POS]-z[:,POS])/y[:,POS]).mean(1),
                            (abs(y[:,44:]-z[:,44:])/y[:,44:]).mean(1),abs(y[:,14]-z[:,14]),np.maximum(y[:,14]-z[:,14],0)])
def metrics(y,z,err):
    m=dict(IdVg_decade=float(err[:,0].mean()),IdVd_relative=float(err[:,1].mean()),Cgg_relative=float(err[:,2].mean()),
           p95_Ioff=float(np.quantile(err[:,3],.95)),p95_Ioff_optimism=float(np.quantile(err[:,4],.95)),compatibility=compatibility(z))
    m['illustrative_linear_score']=float(100*np.maximum(0.,1.-err[:,:3].mean(0)/np.array([.1,.1,.1])).mean())
    m['thresholds']={}
    for v in (3e-9,6e-9):
        true=y[:,14]<=np.log10(v);pred=z[:,14]<=np.log10(v)
        m['thresholds'][str(v)]={'true_safe':int(true.sum()),'predicted_safe':int(pred.sum()),'false_safe':int((pred&~true).sum()),'false_abstain':int((~pred&true).sum())}
    return m
def main():
    cells={};pools={k:[]for k in ('B','B_RBF')};ys=[]
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and not d[r.GEO].duplicated().any(),'schema or groups')
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
        folds=np.empty(len(d),int);folds[order]=np.arange(len(d))%5;need(np.array_equal(np.bincount(folds),np.full(5,240)))
        for j in range(5):
            h=folds==j;tr=d.loc[~h];te=d.loc[h];need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'leak')
            arms,diag,err=fit(tr,te,cols);need(set(arms)=={'B','B_RBF'} and not err and diag['other_six_bitwise_equal_B'],'physical fit failed')
            y=te[cols].to_numpy(float);ys.append(y);m={}
            for arm,(_,z) in arms.items():
                q=errors(y,z);pools[arm].append((z,q));m[arm]=metrics(y,z,q)
            a,b=m['B'],m['B_RBF']
            gates={k:bool(b[k]<=1.05*a[k])for k in ('IdVg_decade','IdVd_relative','Cgg_relative')}
            gates['p95_reduction']=b['p95_Ioff']<=.95*a['p95_Ioff'];gates['optimism']=b['p95_Ioff_optimism']<=a['p95_Ioff_optimism']+1e-12
            for v in a['thresholds']:gates['false_safe_'+v]=b['thresholds'][v]['false_safe']<=a['thresholds'][v]['false_safe']
            gates['physical']=not b['compatibility']['invalid'] and not any(b['compatibility']['negative_increment_rows'].values()) and not b['compatibility']['same_bias_endpoint_gt_1e_8_rows']
            cells[p+'_'+str(j)]={'train':len(tr),'held':len(te),'metrics':m,'gates':gates}
    y=np.concatenate(ys);need(len(y)==2400);agg={k:metrics(y,np.concatenate([x[0]for x in arr]),np.concatenate([x[1]for x in arr]))for k,arr in pools.items()}
    out={'scope':'fixed 5-fold full reused TRAIN population, observed simulator nominal labels only; no actual score or adoption','rows':len(y),'cells':cells,'aggregate':agg,'all_gates':all(all(v['gates'].values())for v in cells.values()),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest()}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
